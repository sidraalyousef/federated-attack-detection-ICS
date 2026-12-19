"""Synthetic drift test on SWaT: how much does a small, harmless level change raise false alarms?

Label-free stress test for the drift fixes (e.g. ``conv_ae_augment``). The models, scoring,
threshold and streaming are exactly ``conv_ae_central_final`` (version 2: D1m channels, median
floor c = 0.3, max over channels, psb threshold from validation). Only the attack file is changed:

* From the first second of C2 to the end of the file, ``k`` continuous raw sensors get a
  persistent change: ``offset`` adds ``delta`` (scaled units, 0.05 = 5% of the training range),
  ``gain`` multiplies by ``1 + delta``. Difference channels are not recomputed (a constant
  offset does not change a difference). C1 stays clean, so the rolling median starts normal.
* Continuous = more than 5 distinct training values (the D1 test, no tag names). Which sensors
  is drawn at random per ``draw`` (fixed seeds), the same draws for every model and seed.
* ``delta = 0`` is the clean control. With ``--finetune`` it must reproduce
  ``conv_ae_central_final``; without it, it is the same model with frozen weights.

Reported on C2-C5 (held-back part): FPR, false events per day, F1 and attacks caught, plus
``fpr_rise`` = FPR under drift minus the same model and seed's clean FPR. A model that is robust
to drift has a small ``fpr_rise`` and keeps its attacks.

By default online fine-tuning is OFF (``--finetune`` turns it on): this measures the model's own
robustness. With fine-tuning on, the 6-hourly updates partly absorb the drift for every model.

    python -m experiments.conv_ae_drift_test ^
        --model v2="experiments/conv_ae_winners/outputs/final/weights/diffc_D1_seed{seed}.pt" ^
        --model aug="experiments/conv_ae_augment/outputs/swat_aug_seed{seed}.pt"

Augmentation was trained with offsets up to 3% and gains up to 5%, so deltas of 0.02 are partly
inside its training range; 0.05 and 0.10 are beyond it. Judge on all three.

Single sensors (``--channels AIT202 AIT203``): each named sensor drifts on its own, as its own
"draw", to find which sensor breaks the model. Each row also lists the channels that set the
score in the alarmed windows of C2-C5 (``top_alarm_channels``), to see what raises the alarms.

    python -m experiments.conv_ae_drift_test --model v2="..." --seeds 1 --deltas 0.3 ^
        --channels AIT202 AIT203 AIT504 PIT502 --out experiments/conv_ae_drift_test_single

Bar strength (``--bar-strength``, default 0.25 as in version 2): 1.0 judges every channel against
its own normal ratio level. Rows get the model name ``<name>_bs<value>`` when it is not 0.25, so
both can share one output folder. With ``--finetune`` and no drift, the ``none`` row is the clean
C2-C5 result of that setting.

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
from experiments.conv_ae_winners import metrics
from src.data_loaders.clients import points_from_clients
from src.data_loaders.differences import LAG
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import ratio_to_threshold
from src.models import ConvAE, sensor_errors
from src.models.online import BAR_STRENGTH, stream_scores

OUT = Path("experiments/conv_ae_drift_test")
HELD = ["C2", "C3", "C4", "C5"]
KEY = ["model", "seed", "kind", "delta", "draw"]


def drift_channels(feats, x_train, k: int, draw: int) -> np.ndarray:
    raw = [i for i, f in enumerate(feats)
           if not str(f).startswith(f"d{LAG}_") and len(np.unique(x_train[:, i])) > 5]
    rng = np.random.default_rng(1000 + draw)
    return np.sort(rng.choice(raw, size=k, replace=False))


def drifted(series, names, ch, kind: str, delta: float):
    out = []
    for x, name in zip(series, names):
        if delta and name != "C1":
            x = x.copy()
            if kind == "offset":
                x[:, ch] += delta
            else:
                x[:, ch] *= 1 + delta
        out.append(x)
    return out


def run(state, series, clients, val_err, train_w, seed, finetune, feats, bar_strength):
    net = ConvAE(n_features=val_err.shape[1], window=WINDOW)
    net.load_state_dict(state)
    with median_floor(plant_floor(val_err, FLOOR_C)):
        o = stream_scores(net, series, val_err, seed=seed, device="cpu", verbose=False,
                          finetune=finetune, train_windows=train_w if finetune else None,
                          return_top=True, bar_strength=bar_strength)
    ratios = [ratio_to_threshold(s, t) for s, t in zip(o["scores"], o["thresholds"])]
    s, y, g = points_from_clients(ratios, clients)
    held = [i for i, c in enumerate(clients) if c["name"] in HELD]
    top = np.concatenate([np.asarray(o["top"][i])[np.asarray(ratios[i]) > 1] for i in held])
    top = pd.Series(feats[top[top >= 0]]).value_counts()
    share = " ".join(f"{n}:{v / max(top.sum(), 1):.0%}" for n, v in top.head(5).items())
    return {**metrics(s, y, g, HELD), "top_alarm_channels": share}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", action="append", required=True,
                   help='name="path with {seed}", repeat for each model')
    p.add_argument("--path", default="data/raw/swat")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    p.add_argument("--kinds", nargs="+", choices=["offset", "gain"], default=["offset"])
    p.add_argument("--k", type=int, default=3, help="sensors that drift")
    p.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2], help="random sensor sets")
    p.add_argument("--channels", nargs="+", default=None,
                   help="drift these sensors one at a time instead of random sets")
    p.add_argument("--finetune", action="store_true", help="online fine-tuning on (default off)")
    p.add_argument("--bar-strength", type=float, default=BAR_STRENGTH,
                   help="0 = one shared bar, 1 = fully per-channel bars (version 2: 0.25)")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    models = dict(m.split("=", 1) for m in a.model)
    if a.bar_strength != BAR_STRENGTH:
        models = {f"{k}_bs{a.bar_strength:g}": v for k, v in models.items()}
    out = a.out / ("finetune" if a.finetune else "no_finetune")
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.csv"
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {tuple(str(r[k]) for k in KEY) for r in rows}

    d, streams = load("swat", a.path)
    cols = pick_channels(d, "D1m")
    clients, train, val = streams[0]
    feats = np.array(d["features"])[cols]
    x_train = train[:, cols]
    base = [c["attack"][:, cols] for c in clients]
    names = [c["name"] for c in clients]
    train_w = make_windows(x_train, WINDOW, TRAIN_STRIDE)
    if a.channels:
        bad = [c for c in a.channels if c not in list(feats)]
        if bad:
            raise SystemExit(f"unknown channels: {bad}")
        sets = {c: np.array([list(feats).index(c)]) for c in a.channels}
    else:
        sets = {str(dr): drift_channels(feats, x_train, a.k, dr) for dr in a.draws}
    for dr, ch in sets.items():
        print(f"draw {dr}: {', '.join(feats[ch])}", flush=True)
    conds = [("none", 0.0, "-1")] + [(k, dl, dr) for k in a.kinds for dl in a.deltas for dr in sets]

    for name, pattern in models.items():
        for seed in a.seeds:
            state = torch.load(pattern.format(seed=seed), map_location="cpu")
            net = ConvAE(n_features=len(cols), window=WINDOW)
            net.load_state_dict(state)
            val_err = np.full((len(val), len(cols)), np.nan)
            val_err[WINDOW - 1:] = sensor_errors(net, make_windows(val[:, cols], WINDOW, EVAL_STRIDE), device="cpu")
            for kind, delta, draw in conds:
                key = (name, str(seed), kind, str(delta), draw)
                if key in done:
                    continue
                t0 = time.perf_counter()
                series = drifted(base, names, sets.get(draw), kind, delta)
                m = run(state, series, clients, val_err, train_w, seed, a.finetune, feats, a.bar_strength)
                rows.append({"model": name, "seed": seed, "kind": kind, "delta": delta, "draw": draw,
                             "channels": " ".join(feats[sets[draw]]) if draw in sets else "", **m})
                pd.DataFrame(rows).to_csv(runs_path, index=False)
                print(f"  {name} seed {seed} {kind} {delta:+.2f} draw {draw}: FPR {m['fpr']:.2%} "
                      f"F1 {m['raw_f1']:.3f} attacks {m['attacks']}/{m['n_attacks']} "
                      f"({time.perf_counter() - t0:.0f} s)  alarms set by: {m['top_alarm_channels']}",
                      flush=True)

    df = pd.DataFrame(rows)
    df["draw"] = df["draw"].astype(str)
    clean = df[df["kind"] == "none"].set_index(["model", "seed"])["fpr"]
    df["fpr_rise"] = df["fpr"] - df.set_index(["model", "seed"]).index.map(clean)
    summ = (df.groupby(["model", "kind", "delta"])
              [["fpr", "fpr_rise", "false_events_per_day", "raw_f1", "attacks"]].mean().reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print("\nmean over seeds and draws (C2-C5):")
        print(summ.to_string(index=False))
        if a.channels:
            per = (df.groupby(["model", "draw", "delta"])[["fpr", "fpr_rise", "raw_f1", "attacks"]]
                     .mean().reset_index())
            per.to_csv(out / "summary_per_channel.csv", index=False)
            print("\nper drifted sensor (mean over seeds):")
            print(per.to_string(index=False))


if __name__ == "__main__":
    main()
