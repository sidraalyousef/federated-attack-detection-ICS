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

Run from the repo root:

    python -m experiments.conv_ae_winners                          # both models, seeds 0 1 2
    python -m experiments.conv_ae_winners --models psb --seeds 0   # quick run
    python -m experiments.conv_ae_winners --weights-dir <dir>      # reuse <dir>/<model>_seed<k>.pt

Outputs (gitignored): ``experiments/conv_ae_winners/outputs/``: ``runs.csv`` (one row per
model x seed x split), ``summary.csv`` (mean ± std), ``scores/<model>_seed<k>.npz``,
``weights/<model>_seed<k>.pt``.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loaders.channel_kinds import DIFF_SETS, diff_channels
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.differences import LAG, add_differences
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import evaluate, random_scores
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.eval.late_alarms import evaluate_with_grace
from src.eval.recovery import alarms, detection_delays, false_events_per_day
from src.models import ConvAE, sensor_errors, train_ae
from src.models.online import stream_scores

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
    return p.parse_args()


def data_for(model: str, d0: dict) -> dict:
    if not MODELS[model][0]:
        return d0
    return add_differences(d0, LAG, only=diff_channels(d0["features"], DIFF_SETS["S2"]))


def get_model(model: str, d: dict, train_w, seed: int, args) -> ConvAE:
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
             weight_avg=MODELS[model][1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), cache)
    print(f"  {model} seed {seed}: trained in {time.perf_counter() - t0:.0f} s", flush=True)
    return net


def score(model: str, d: dict, seed: int, args):
    clients = split_clients(d, n_clients=5)
    train_w = make_windows(d["train"])
    net = get_model(model, d, train_w, seed, args)
    val_err = np.full((len(d["val"]), d["train"].shape[1]), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, make_windows(d["val"], stride=EVAL_STRIDE),
                                         device=args.device)
    out = stream_scores(copy.deepcopy(net), [c["attack"] for c in clients], val_err,
                        train_windows=train_w, finetune=True, seed=seed, device=args.device,
                        verbose=False)
    ratios = [ratio_to_threshold(s, t) for s, t in zip(out["scores"], out["thresholds"])]
    return points_from_clients(ratios, clients)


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
    (args.out / "scores").mkdir(parents=True, exist_ok=True)
    print("Loading and preprocessing SWaT ...", flush=True)
    d0 = prepare_swat(args.raw_dir)
    rows = []
    for model in args.models:
        d = data_for(model, d0)
        print(f"== {model}: {d['train'].shape[1]} channels", flush=True)
        for seed in args.seeds:
            path = args.out / "scores" / f"{model}_seed{seed}.npz"
            if path.exists():
                z = np.load(path)
                s, y, g = z["scores"].astype(float), z["labels"], z["groups"]
            else:
                t0 = time.perf_counter()
                s, y, g = score(model, d, seed, args)
                np.savez_compressed(path, scores=s.astype(np.float32), labels=y, groups=g)
                print(f"  {model} seed {seed}: streamed in {time.perf_counter() - t0:.0f} s", flush=True)
            for split, clients in SPLITS.items():
                rows.append({"model": model, "seed": seed, "split": split, **metrics(s, y, g, clients)})
            r = rows[-2]
            print(f"  {model} seed {seed}: C2-C5 raw F1 {r['raw_f1']:.3f}, false alarms "
                  f"{r['fpr']:.2%}, attacks {r['attacks']}/{r['n_attacks']}", flush=True)
    # random sanity check on the same seconds
    s_r = random_scores(len(s), seed=0)
    s_r = s_r / np.percentile(random_scores(100_000, seed=1), 99)
    s_r[np.isnan(s)] = np.nan
    for split, clients in SPLITS.items():
        rows.append({"model": "random", "seed": 0, "split": split, **metrics(s_r, y, g, clients)})

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "runs.csv", index=False)
    cols = [c for c in runs.columns if c not in ("model", "seed", "split")]
    summary = runs.groupby(["split", "model"], sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(args.out / "summary.csv")
    pd.set_option("display.width", 220)
    show = ["precision", "recall", "raw_f1", "etapr_f1", "auprc", "fpr", "attacks",
            "attacks_late", "false_events_per_day"]
    print(runs.groupby(["split", "model"], sort=False)[show].mean().round(4).to_string())


if __name__ == "__main__":
    main()
