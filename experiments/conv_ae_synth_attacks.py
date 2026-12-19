"""Synthetic stealthy attacks on SWaT C4: does the model see attacks that stay in normal range?

A label-free development benchmark for the failure seen on WADI/HAI (subtle, in-range attacks).
C4 is the one client with no real attacks. Known anomalies are injected into it, and the model
streams C1, C2, C3 (unchanged) and then the injected C4, exactly as in ``conv_ae_central_final``
(validation threshold, psb, median floor c = 0.3, online fine-tuning). Only C4 is scored. The
warm-up through C1-C3 matters: C4 is 3 days after validation, and a stream that starts cold at
C4 alarms on almost every second (the drifted analysers; the 24 h median needs ~12 h to move).

FIXED BEFORE ANY RESULT (do not tune models on this benchmark):

* Sensors: continuous raw channels (> 5 distinct training values, no tag names). Each injection
  picks one at random (seed 2026), the same choices for every model and seed.
* Placement: one injection per slot; slots start 1.5 h into C4 and are 2.5 h apart, so the
  rolling median and alarms of one injection never overlap the next. Same slots for every type.
* Types (on the scaled raw value; its lag-10 difference channel is recomputed to match):
    replay  values replaced by the sensor's own values from 1 h earlier, 20 min (plausible
            values that no longer fit the rest of the plant)
    freeze  held at the value of the first injected second, 20 min (spoofed reading)
    bias    + size x training std (random sign), 20 min; sizes 0.5, 1, 2
    ramp    0 -> size x training std (random sign) over 60 min; sizes 1, 2
* One clean C4 run per model and seed gives the false-alarm baseline.

Reported per model, type and size (mean over seeds): injections caught (more alarm seconds
inside the injection than the clean run of the same model and seed had in the same window, so
background false alarms do not count), share of injected seconds alarmed, AUROC and AUPR of the score with the injected seconds as
positives, and the clean FPR.

Models are ``name:k=path`` with ``{seed}`` in the path; k = seconds per step (1 = version 2,
10 = ``conv_ae_ds``). ConvAE or masked model is read from the weights file:

    python -m experiments.conv_ae_synth_attacks ^
        --model v2:1="experiments/conv_ae_winners/outputs/final/weights/diffc_D1_seed{seed}.pt" ^
        --model ds10:10="experiments/conv_ae_ds/outputs/swat_k10_seed{seed}.pt"

Resumable: finished rows in ``runs.csv`` are skipped.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_central_dev import FLOOR_C, pick_channels
from experiments.conv_ae_central_final import load
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_ds import downsample, to_seconds
from experiments.conv_ae_winners import metrics
from src.data_loaders.differences import LAG
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import DAY_S, ratio_to_threshold
from src.eval.recovery import alarms
from src.models import sensor_errors
from src.models.masked_conv_ae import build_model
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_synth_attacks")
SLOT_START, SLOT_GAP = 5_400, 9_000
SHORT, RAMP = 1_200, 3_600
SCENARIOS = [("replay", 0.0), ("freeze", 0.0), ("bias", 0.5), ("bias", 1.0), ("bias", 2.0),
             ("ramp", 1.0), ("ramp", 2.0)]
KEY = ["model", "seed", "kind", "size"]


def plan(n_rows, continuous, rng):
    """(start, sensor, sign) per slot; the same for every scenario."""
    starts = np.arange(SLOT_START, n_rows - RAMP - 600, SLOT_GAP)
    return [(int(s), int(rng.choice(continuous)), int(rng.choice([-1, 1]))) for s in starts]


def inject(x, kind, size, slots, std, diff_of, diff_scale):
    """Copy of ``x`` with the injections, labels per row, and the recomputed differences."""
    x = x.copy()
    y = np.zeros(len(x), dtype=np.int8)
    for s, i, sign in slots:
        n = RAMP if kind == "ramp" else SHORT
        e = s + n
        if kind == "replay":
            x[s:e, i] = x[s - 3_600:e - 3_600, i]
        elif kind == "freeze":
            x[s:e, i] = x[s, i]
        elif kind == "bias":
            x[s:e, i] += sign * size * std[i]
        elif kind == "ramp":
            x[s:e, i] += sign * size * std[i] * np.linspace(0, 1, n)
        y[s:e] = 1
        j = diff_of.get(i)
        if j is not None:                       # keep the difference channel consistent
            lo, hi = max(s - LAG, LAG), min(e + LAG, len(x))
            x[lo:hi, j] = (x[lo:hi, i] - x[lo - LAG:hi - LAG, i]) / diff_scale[i]
    return x, y


def score(state, k, before, x, train, val, seed, feats):
    """Per-second score / threshold of ``x``, streamed after the series in ``before``."""
    stride = max(1, TRAIN_STRIDE // k)
    tr, va, xs = downsample(train, k), downsample(val, k), downsample(x, k)
    pre = [downsample(b, k) for b in before]
    net = build_model(feats, WINDOW, state)
    val_err = np.full((len(va), x.shape[1]), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, make_windows(va, WINDOW, EVAL_STRIDE), device="cpu")
    with median_floor(plant_floor(val_err, FLOOR_C)):
        o = stream_scores(net, pre + [xs], val_err, seed=seed, device="cpu", verbose=False,
                          train_windows=make_windows(tr, WINDOW, stride), threshold_window=DAY_S // k,
                          update_every=6 * 3_600 // k, finetune_stride=stride)
    return to_seconds(ratio_to_threshold(o["scores"][-1], o["thresholds"][-1]), len(xs), len(x), k)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", action="append", required=True, help='name:k="path with {seed}"')
    p.add_argument("--path", default="data/raw/swat")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    models = {}
    for m in a.model:
        head, path = m.split("=", 1)
        name, k = head.split(":")
        models[name] = (int(k), path)
    a.out.mkdir(parents=True, exist_ok=True)
    runs_path = a.out / "runs.csv"
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {(str(r["model"]), str(r["seed"]), str(r["kind"]), str(r["size"])) for r in rows}

    d, streams = load("swat", a.path)
    cols = pick_channels(d, "D1m")
    feats = list(np.array(d["features"])[cols])
    clients, train, val = streams[0]
    c4 = next(c for c in clients if c["name"] == "C4")
    if np.asarray(c4["attack_labels"]).any():
        raise SystemExit("C4 has real attack labels; this benchmark needs an attack-free client")
    train, val, x4 = train[:, cols], val[:, cols], c4["attack"][:, cols]
    before = [c["attack"][:, cols] for c in clients[:[c["name"] for c in clients].index("C4")]]
    prefix = f"d{LAG}_"
    raw_idx = {f: i for i, f in enumerate(feats) if not f.startswith(prefix)}
    continuous = [i for f, i in raw_idx.items() if len(np.unique(train[:, i])) > 5]
    diff_of = {raw_idx[f[len(prefix):]]: j for j, f in enumerate(feats)
               if f.startswith(prefix) and f[len(prefix):] in raw_idx}
    scale = np.asarray(d.get("diff_scale", []), dtype=float)
    diff_names = [f[len(prefix):] for f in d["features"] if f.startswith(prefix)]
    diff_scale = {raw_idx[n]: s for n, s in zip(diff_names, scale) if n in raw_idx}
    if set(diff_of) - set(diff_scale):
        raise SystemExit("missing diff_scale for some difference channels")
    std = train.std(axis=0)
    slots = plan(len(x4), continuous, np.random.default_rng(2026))
    print(f"C4: {len(x4) / 3600:.1f} h, {len(slots)} injections per scenario on sensors "
          f"{sorted({feats[i] for _, i, _ in slots})}", flush=True)

    scen = [("none", 0.0)] + SCENARIOS
    for name, (k, pattern) in models.items():
        for seed in a.seeds:
            state = None
            for kind, size in scen:
                key = (name, str(seed), kind, str(size))
                if key in done:
                    continue
                if state is None:
                    state = torch.load(pattern.format(seed=seed), map_location="cpu")
                t0 = time.perf_counter()
                if kind == "none":
                    x, y = x4, np.zeros(len(x4), dtype=np.int8)
                else:
                    x, y = inject(x4, kind, size, slots, std, diff_of, diff_scale)
                s = score(state, k, before, x, train, val, seed, feats)
                g = np.full(len(x), "C4")
                valid = ~np.isnan(s)
                al = alarms(s) & valid
                row = {"model": name, "k": k, "seed": seed, "kind": kind, "size": size,
                       "fpr": float(al[(y == 0) & valid].mean())}
                for lbl, n in (("short", SHORT), ("ramp", RAMP)):       # alarm seconds per slot
                    row[f"slot_{lbl}"] = " ".join(str(int(al[st:st + n].sum())) for st, _, _ in slots)
                if kind != "none":
                    m = metrics(s, y, g, ["C4"])
                    hit = [bool(al[st:st + (RAMP if kind == "ramp" else SHORT)].any()) for st, _, _ in slots]
                    row.update(caught=sum(hit), n=len(hit), seconds_alarmed=float(al[y == 1].mean()),
                               auroc=m["auroc"], aupr=m["auprc"], f1=m["raw_f1"],
                               caught_sensors=" ".join(feats[i] for (_, i, _), h in zip(slots, hit) if h))
                rows.append(row)
                pd.DataFrame(rows).to_csv(runs_path, index=False)
                extra = (f"caught {row['caught']}/{row['n']}, {row['seconds_alarmed']:.0%} of seconds, "
                         f"AUROC {row['auroc']:.3f} AUPR {row['aupr']:.3f}" if kind != "none" else "")
                print(f"  {name} seed {seed} {kind} {size:g}: FPR {row['fpr']:.2%} {extra} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    if "slot_short" in df:
        clean = df[df.kind == "none"].set_index(["model", "seed"])
        net = []
        for _, r in df.iterrows():
            lbl = "slot_ramp" if r.kind == "ramp" else "slot_short"
            if r.kind == "none" or not isinstance(r.get(lbl), str) or (r.model, r.seed) not in clean.index \
                    or not isinstance(clean.loc[(r.model, r.seed), lbl], str):
                net.append(np.nan)
                continue
            inj_s = np.array(r[lbl].split(), dtype=int)
            cln_s = np.array(clean.loc[(r.model, r.seed), lbl].split(), dtype=int)
            net.append(int((inj_s > cln_s).sum()))
        df["caught_net"] = net
        df.to_csv(runs_path, index=False)
    inj = df[df.kind != "none"]
    cols_ = ["caught", "caught_net", "n", "seconds_alarmed", "auroc", "aupr"]
    summ = inj.groupby(["kind", "size", "model"])[[c for c in cols_ if c in inj]].mean()
    clean = df[df.kind == "none"].groupby("model")["fpr"].mean()
    summ.to_csv(a.out / "summary.csv")
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print("\nclean C4 false-alarm rate (mean over seeds):")
        print(clean.to_string())
        print("\ninjections, mean over seeds:")
        print(summ.to_string())


if __name__ == "__main__":
    main()
