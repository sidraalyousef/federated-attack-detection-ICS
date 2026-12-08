"""The two ConvAE models we keep, trained, streamed and evaluated with every metric.

* ``psb``   : psb_online, the winner. ConvAE on the 43 sensors, plain training.
* ``diffc`` : diffc_psb + SWA, the high-recall alternative. ConvAE on the 43
              sensors + 12 rate-of-change channels (lag-10 differences of the
              LIT and FIT sensors), trained with stochastic weight averaging.

Both use the psb alarm rule (per-sensor 24 h rolling median, bar strength 0.25,
threshold = validation 99th percentile) and online fine-tuning every 6 h
(``src.models.online.stream_scores``). See ``experiments/CONV_AE.md``.

Protocol: client C1 is the development client (settings were chosen there),
C2-C5 is the held-out test (headline). Report mean ± std over seeds.

Two name-free options (``experiments/conv_ae_generic.py``, ``RESULTS_generic.md``):

* ``--diff-rule {S2,D1,D2}``: which channels get a difference in diffc. ``S2``
  (default, tag names: LIT + FIT) reproduces the results above; ``D1`` / ``D2``
  use the kinds inferred from the training data (``channel_profile``). The model
  is then named ``diffc_D1`` / ``diffc_D2``.
* ``--transient``: also score each model with transient bars
  (``src.eval.transient``), as ``<model>_tb``. Same weights, no retraining.

Safer online fine-tuning (``experiments/conv_ae_safe_ft.py``, ``RESULTS_safe_ft.md``):

* ``--safe-ft``: also stream each model with the fine-tuning guards
  (``src.models.online.SAFE_FT``), as ``<model>_sft``. S2 only.
* ``--no-ft``: also stream each model without fine-tuning, as ``<model>_noft``.
* ``--skip-plain``: only the variants above (e.g. when running them in parallel).

Run from the repo root:

    python -m experiments.conv_ae_winners                          # both models, seeds 0 1 2
    python -m experiments.conv_ae_winners --models psb --seeds 0   # quick run
    python -m experiments.conv_ae_winners --weights-dir <dir>      # reuse <dir>/<model>_seed<k>.pt
    python -m experiments.conv_ae_winners --transient --out experiments/conv_ae_winners/outputs/generic
    python -m experiments.conv_ae_winners --safe-ft --no-ft --out experiments/conv_ae_winners/outputs/safe_ft

Outputs (gitignored): ``experiments/conv_ae_winners/outputs/``: ``runs.csv`` (one row per
model x seed x split), ``summary.csv`` (mean ± std), ``scores/<model>_seed<k>.npz``,
``weights/<model>_seed<k>.pt``, and ``updates.csv`` (the fine-tuning log, one row per
6-h block).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loaders.channel_kinds import DIFF_SETS, diff_channels
from src.data_loaders.channel_profile import diff_rule_channels, frame, infer_kinds, switch_events
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.differences import LAG, add_differences
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import evaluate, random_scores
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.eval.late_alarms import evaluate_with_grace
from src.eval import transient as tr
from src.eval.recovery import alarms, detection_delays, false_events_per_day
from src.models import ConvAE, sensor_errors, train_ae
from src.models.online import SAFE_FT, stream_scores

OUT_DIR = Path("experiments/conv_ae_winners/outputs")
MODELS = {
    # name: (difference channels?, train_ae weight averaging)
    "psb": (False, None),
    "diffc": (True, "swa"),
}
SPLITS = {"C1 (dev)": ["C1"], "C2-C5 (test)": ["C2", "C3", "C4", "C5"],
          "C1-C5 (whole file)": ["C1", "C2", "C3", "C4", "C5"]}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--weights-dir", type=Path, default=None,
                   help="load <dir>/<model>_seed<k>.pt instead of training, if it exists")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--diff-rule", default="S2", choices=["S2", "D1", "D2"],
                   help="difference channels for diffc: S2 (tag names) or D1/D2 (inferred)")
    p.add_argument("--transient", action="store_true",
                   help="also score every model with transient bars (<model>_tb)")
    p.add_argument("--only-transient", action="store_true",
                   help="score only the _tb variants (with --transient)")
    p.add_argument("--safe-ft", action="store_true",
                   help="also stream every model with safer fine-tuning (<model>_sft)")
    p.add_argument("--no-ft", action="store_true",
                   help="also stream every model without fine-tuning (<model>_noft)")
    p.add_argument("--skip-plain", action="store_true",
                   help="only the --safe-ft / --no-ft variants")
    p.add_argument("--train-only", action="store_true", help="train / cache weights, then stop")
    p.add_argument("--threads", type=int, default=3,
                   help="torch CPU threads (default 3; also set OMP_NUM_THREADS to the same "
                        "value). Training and fine-tuning numerics depend on it, so keep it "
                        "fixed across runs that are compared")
    return p.parse_args()


FT_SUFFIX = {"ft": "", "sft": "_sft", "noft": "_noft"}


def model_name(model: str, rule: str = "S2", tb: bool = False, ft: str = "ft") -> str:
    """``diffc`` with a data rule becomes ``diffc_D1`` / ``diffc_D2``; ``_tb`` = transient bars;
    ``_sft`` = safer fine-tuning, ``_noft`` = no fine-tuning."""
    name = model + (f"_{rule}" if MODELS[model][0] and rule != "S2" else "")
    return name + ("_tb" if tb else "") + FT_SUFFIX[ft]


def diff_set(d0: dict, rule: str) -> list[str]:
    if rule == "S2":
        return diff_channels(d0["features"], DIFF_SETS["S2"])
    return diff_rule_channels(frame(d0, "train"), rule)


def data_for(model: str, d0: dict, rule: str = "S2") -> dict:
    if not MODELS[model][0]:
        return d0
    return add_differences(d0, LAG, only=diff_set(d0, rule))


def transient_inputs(d0: dict, clients: list[dict]) -> dict:
    """Switch events of the discrete channels (kinds inferred on train), read from the
    raw streams: validation, and each client's attack data (with the switches of the
    previous client that still reach its first windows)."""
    kinds = infer_kinds(frame(d0, "train"))
    disc = [c for c, k in kinds.items() if k == "discrete"]
    val_ev = switch_events(frame(d0, "val"), disc)
    att_ev = switch_events(frame(d0, "attack"), disc)
    look = WINDOW + tr.H
    return {"val_events": val_ev,
            "events": [tr.series_events(att_ev, *c["attack_rows"], look) for c in clients]}


def get_model(model: str, d: dict, train_w, seed: int, args) -> ConvAE:
    """``model`` is the weights name (``psb``, ``diffc``, ``diffc_D2``, ...)."""
    torch.manual_seed(seed)
    net = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
    cache = args.out / "weights" / f"{model}_seed{seed}.pt"
    src = args.weights_dir / f"{model}_seed{seed}.pt" if args.weights_dir else None
    for path in (src, cache):
        if path is not None and path.exists():
            net.load_state_dict(torch.load(path, map_location="cpu"))
            print(f"  {model} seed {seed}: loaded {path}", flush=True)
            return net
    t0 = time.perf_counter()
    print(f"  {model} seed {seed}: training {args.epochs} epochs ...", flush=True)
    train_ae(net, train_w, epochs=args.epochs, seed=seed, device=args.device, verbose=False,
             weight_avg=MODELS[model.split("_")[0]][1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), cache)
    print(f"  {model} seed {seed}: trained in {time.perf_counter() - t0:.0f} s", flush=True)
    return net


def score(weights: str, d: dict, seed: int, args, d0: dict | None = None, tb: bool = False,
          ft: str = "ft"):
    """Stream one model; returns ``(scores, labels, groups, extra)``. ``extra`` holds the
    per-second top channel, the fine-tuning log (``updates``, JSON) and, with ``tb``, what
    the transient bars learned. ``ft``: "ft" (plain), "sft" (``SAFE_FT``) or "noft"."""
    clients = split_clients(d, n_clients=5)
    train_w = make_windows(d["train"])
    net = get_model(weights, d, train_w, seed, args)
    val_err = np.full((len(d["val"]), d["train"].shape[1]), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, make_windows(d["val"], stride=EVAL_STRIDE),
                                         device=args.device)
    transient = transient_inputs(d0 if d0 is not None else d, clients) if tb else None
    out = stream_scores(copy.deepcopy(net), [c["attack"] for c in clients], val_err,
                        train_windows=train_w, finetune=ft != "noft", seed=seed,
                        device=args.device, verbose=False, transient=transient, return_top=True,
                        safe_ft=dict(SAFE_FT) if ft == "sft" else None)
    ratios = [ratio_to_threshold(s, t) for s, t in zip(out["scores"], out["thresholds"])]
    s, y, g = points_from_clients(ratios, clients)
    top, _, _ = points_from_clients([t.astype(float) for t in out["top"]], clients)
    extra = {"top": np.where(np.isnan(top), -1, top).astype(np.int16)}
    if tb:
        t = out["transient"]
        mask = np.zeros((len(s), d["train"].shape[1]), dtype=bool)
        row = 0
        for c, m in zip(clients, t["masks"]):
            mask[row + WINDOW - 1: row + len(c["attack"])] = m
            row += len(c["attack"])
        extra.update(mask=mask, val_mask=t["val_mask"], bar_steady=t["bar_steady"],
                     bar_trans=t["bar_trans"], used=t["used"], lift=t["lift"].to_numpy(),
                     lift_rows=np.array(t["lift"].index, dtype=str),
                     links=json.dumps({a: {str(k): v for k, v in ch.items()}
                                       for a, ch in t["links"].items()}),
                     n_val_events=json.dumps(t["n_val_events"]))
    extra["features"] = np.array(d["features"], dtype=str)
    names = [c["name"] for c in clients]
    extra["updates"] = json.dumps([{**u, "client": names[u["series"]]} for u in out["updates"]])
    return s, y, g, extra


def metrics(s, y, g, clients) -> dict:
    m = np.isin(g, clients)
    s, y, g = s[m], y[m], g[m]
    r = pooled_evaluate(s, y, g, 1.0) if len(clients) > 1 else evaluate(s, y, 1.0)
    late = evaluate_with_grace(s, y, 1.0, include_etapr=False)
    delays = detection_delays(alarms(s), y)
    valid = ~np.isnan(s)
    return {"precision": r["raw_precision"], "recall": r["raw_recall"], "raw_f1": r["raw_f1"],
            "pa_f1": r["pa_f1"], "pak_auc_f1": r["pak_auc_f1"],
            "etapr_precision": r.get("etapr_precision"), "etapr_recall": r.get("etapr_recall"),
            "etapr_f1": r.get("etapr_f1"), "auroc": r["auroc"], "auprc": r["auprc"],
            "fpr": r["fpr"], "attacks": r["n_segments_detected"], "n_attacks": r["n_segments"],
            "attacks_late": late["attacks_caught_grace"],
            "median_delay_s": float(np.nanmedian(delays)) if np.isfinite(delays).any() else np.nan,
            "false_events_per_day": false_events_per_day(alarms(s) & valid, y, g, valid)}


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    omp = os.environ.get("OMP_NUM_THREADS")
    if args.threads and omp != str(args.threads):
        print(f"WARNING: OMP_NUM_THREADS={omp}, --threads {args.threads}: set both to the same "
              "value for reproducible numbers", flush=True)
    (args.out / "scores").mkdir(parents=True, exist_ok=True)
    print("Loading and preprocessing SWaT ...", flush=True)
    d0 = prepare_swat(args.raw_dir)
    rows, upd = [], []
    tbs = [False, True] if args.transient else [False]
    if args.only_transient:
        tbs = [True]
    fts = ([] if args.skip_plain else ["ft"]) + ["sft"] * args.safe_ft + ["noft"] * args.no_ft
    if args.safe_ft and args.diff_rule != "S2":
        raise SystemExit("--safe-ft is run with S2 only")
    variants = [(tb, ft) for tb in tbs for ft in fts]
    for model in args.models:
        d = data_for(model, d0, args.diff_rule)
        weights = model_name(model, args.diff_rule)
        print(f"== {weights}: {d['train'].shape[1]} channels", flush=True)
        if args.train_only:
            for seed in args.seeds:
                get_model(weights, d, make_windows(d["train"]), seed, args)
            continue
        for tb, ft in variants:
            name = model_name(model, args.diff_rule, tb, ft)
            for seed in args.seeds:
                path = args.out / "scores" / f"{name}_seed{seed}.npz"
                if path.exists():
                    z = np.load(path)
                    s, y, g = z["scores"].astype(float), z["labels"], z["groups"]
                    log = json.loads(str(z["updates"])) if "updates" in z.files else []
                else:
                    t0 = time.perf_counter()
                    s, y, g, extra = score(weights, d, seed, args, d0=d0, tb=tb, ft=ft)
                    np.savez_compressed(path, scores=s.astype(np.float32), labels=y, groups=g, **extra)
                    log = json.loads(extra["updates"])
                    print(f"  {name} seed {seed}: streamed in {time.perf_counter() - t0:.0f} s", flush=True)
                upd += [{"model": name, "seed": seed, **u} for u in log]
                for split, clients in SPLITS.items():
                    rows.append({"model": name, "seed": seed, "split": split,
                                 **metrics(s, y, g, clients)})
                r = rows[-2]
                print(f"  {name} seed {seed}: C2-C5 raw F1 {r['raw_f1']:.3f}, false alarms "
                      f"{r['fpr']:.2%}, attacks {r['attacks']}/{r['n_attacks']}", flush=True)
    if not rows:
        return
    # random sanity check on the same seconds
    s_r = random_scores(len(s), seed=0)
    s_r = s_r / np.percentile(random_scores(100_000, seed=1), 99)
    s_r[np.isnan(s)] = np.nan
    for split, clients in SPLITS.items():
        rows.append({"model": "random", "seed": 0, "split": split, **metrics(s_r, y, g, clients)})

    runs = pd.DataFrame(rows)
    runs["threads"] = torch.get_num_threads()
    runs["omp_num_threads"] = omp
    runs.to_csv(args.out / "runs.csv", index=False)
    if upd:
        pd.DataFrame(upd).to_csv(args.out / "updates.csv", index=False)
    cols = [c for c in runs.columns
            if c not in ("model", "seed", "split", "threads", "omp_num_threads")]
    summary = runs.groupby(["split", "model"], sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(args.out / "summary.csv")
    pd.set_option("display.width", 220)
    show = ["precision", "recall", "raw_f1", "etapr_f1", "auprc", "fpr", "attacks",
            "attacks_late", "false_events_per_day"]
    print(runs.groupby(["split", "model"], sort=False)[show].mean().round(4).to_string())


if __name__ == "__main__":
    main()
