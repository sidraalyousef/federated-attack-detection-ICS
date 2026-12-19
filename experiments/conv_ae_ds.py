"""Version 2 on SWaT at 10 s resolution: the model sees 10 minutes per window instead of 1.

Change tested: every series is down-sampled to the median of each block of ``k`` seconds
(default 10) before windowing. Everything else is version 2 (``conv_ae_central_dev/NOTES.md``):
D1m channels (raw + lag-10 s differences, computed at 1 s before down-sampling), ConvAE +
SWA, 20 epochs, window 60 steps, psb with bar strength 0.25, median floor c = 0.3, max over
channels, online fine-tuning. Settings measured in time keep their real-time meaning:

* rolling median: 24 h       -> 86,400 / k steps
* fine-tuning block: 6 h     -> 21,600 / k steps
* training-window stride: 10 s -> max(1, 10 / k) steps (also for fine-tuning windows)

Streaming is the same as ``conv_ae_central_final``: one model through C1-C5 in time order.
Scores are spread back to seconds (every second of a block gets that block's score), so all
metrics are computed at 1 s exactly as before and compare directly with version 2. Note: the
score of a block is known at the block's end, so the earlier seconds of each block get it up to
k - 1 s early (at most 9 s at k = 10).

Reported per seed: the whole attack file (C1-C5, all 35 attacks), C1 (dev) and C2-C5. With ``--k 1`` the settings are version 2's own, as a
same-code control.

    python -m experiments.conv_ae_ds --seeds 0 1 2            # k = 10
    python -m experiments.conv_ae_ds --seeds 0 --k 1          # control (optional)

``--model masked`` trains the relationship model (``src.models.masked_conv_ae``) instead of
the ConvAE, with the same everything else, e.g. ``--model masked --k 1`` for 1 s data.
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
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import DAY_S
from src.models import sensor_errors, train_ae
from src.models.masked_conv_ae import build_model
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_ds")
HELD = ["C2", "C3", "C4", "C5"]


def downsample(x: np.ndarray, k: int) -> np.ndarray:
    """Median of each block of ``k`` rows; a shorter last block is kept."""
    x = np.asarray(x, dtype=np.float32)
    if k == 1:
        return x
    n = len(x) // k * k
    out = np.median(x[:n].reshape(-1, k, x.shape[1]), axis=1)
    if n < len(x):
        out = np.vstack([out, np.median(x[n:], axis=0, keepdims=True)])
    return out.astype(np.float32)


def to_seconds(window_ratio: np.ndarray, n_steps: int, n_seconds: int, k: int) -> np.ndarray:
    """Window scores (window w ends at step w + WINDOW - 1) -> one score per second."""
    steps = np.full(n_steps, np.nan)
    steps[WINDOW - 1:WINDOW - 1 + len(window_ratio)] = window_ratio
    return np.repeat(steps, k)[:n_seconds]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--k", type=int, default=10, help="seconds per step (median of each block)")
    p.add_argument("--path", default="data/raw/swat")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--model", choices=["conv", "masked"], default="conv")
    p.add_argument("--groups", type=int, default=8, help="masked: number of channel groups")
    p.add_argument("--weights", default=None,
                   help="score existing weights instead of training ({seed} in the path), e.g. version 2's")
    p.add_argument("--name", default=None, help="label for the output files (default from model and k)")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    k = a.k
    tag = a.name or (f"k{k}" if a.model == "conv" else f"masked_g{a.groups}_k{k}")
    stride = max(1, TRAIN_STRIDE // k)
    update_every, day = 6 * 3_600 // k, DAY_S // k
    (a.out / "outputs").mkdir(parents=True, exist_ok=True)

    d, streams = load("swat", a.path)
    cols = pick_channels(d, "D1m")
    clients, train, val = streams[0]
    tr, va = downsample(train[:, cols], k), downsample(val[:, cols], k)
    series = [downsample(c["attack"][:, cols], k) for c in clients]
    train_w = make_windows(tr, WINDOW, stride)
    print(f"k = {k} s: {len(cols)} channels, window = {WINDOW * k / 60:.0f} min, {len(train_w)} training "
          f"windows, val {len(va)} steps, attack {sum(map(len, series))} steps", flush=True)

    for seed in a.seeds:
        runs = a.out / f"runs_full_{tag}_seed{seed}.csv"
        if runs.exists():
            continue
        t0 = time.perf_counter()
        wpath = Path(a.weights.format(seed=seed)) if a.weights else \
            a.out / "outputs" / f"swat_{tag}_seed{seed}.pt"
        torch.manual_seed(seed)
        feats = list(np.array(d["features"])[cols])
        net = build_model(feats, WINDOW, kind=a.model, groups=a.groups)
        if a.weights or wpath.exists():
            state = torch.load(wpath, map_location="cpu")
            net = build_model(feats, WINDOW, state)
        else:
            train_ae(net, train_w, epochs=a.epochs, weight_avg="swa", seed=seed, device="cpu", verbose=False)
            torch.save(net.state_dict(), wpath)
        val_err = np.full((len(va), len(cols)), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(net, make_windows(va, WINDOW, EVAL_STRIDE), device="cpu")
        with median_floor(plant_floor(val_err, FLOOR_C)):
            o = stream_scores(net, series, val_err, seed=seed, device="cpu", verbose=False,
                              train_windows=train_w, threshold_window=day, update_every=update_every,
                              finetune_stride=stride)
        s = np.concatenate([to_seconds(sc / th, len(x), len(c["attack"]), k)
                            for sc, th, x, c in zip(o["scores"], o["thresholds"], series, clients)])
        y = np.concatenate([np.asarray(c["attack_labels"]) for c in clients])
        g = np.concatenate([np.full(len(c["attack"]), c["name"]) for c in clients])
        rows = [{"model": tag, "k": k, "seed": seed, "split": name, **metrics(s, y, g, cl)}
                for name, cl in (("all C1-C5", [c["name"] for c in clients]), ("C2-C5", HELD), ("C1", ["C1"]))]
        pd.DataFrame(rows).to_csv(runs, index=False)
        for r in rows:
            print(f"  seed {seed} {r['split']:9s}: F1 {r['raw_f1']:.3f} FPR {r['fpr']:.2%} AUROC {r['auroc']:.3f} "
                  f"AUPR {r['auprc']:.3f} attacks {r['attacks']}/{r['n_attacks']} "
                  f"false ev/day {r['false_events_per_day']:.1f}", flush=True)
        print(f"  seed {seed}: {time.perf_counter() - t0:.0f} s", flush=True)

    files = sorted(a.out.glob(f"runs_full_{tag}_seed*.csv"))
    if files:
        df = pd.concat(map(pd.read_csv, files))
        cols_ = ["raw_f1", "precision", "recall", "fpr", "auroc", "auprc", "etapr_f1", "attacks",
                 "false_events_per_day"]
        summ = df.groupby("split")[cols_].agg(["mean", "std"])
        summ.to_csv(a.out / f"summary_{tag}.csv")
        with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
            print(f"\n{tag}, mean over seeds {sorted(df.seed.unique())}:")
            print(df.groupby("split")[cols_].mean().to_string())


if __name__ == "__main__":
    main()
