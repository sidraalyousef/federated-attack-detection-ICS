"""The three new model versions on WADI.A1, model only (no constant-channel rule).

Same data as ``conv_ae_wadi`` (cleaning in ``src/data_loaders/wadi.py``, incl. the 2B_AIT_002_PV
exclusion; D1m channels; one client W1 = the whole attack file). Each version is trained on WADI
with exactly the settings of its SWaT script; nothing is tuned on WADI:

* ``ds``     ConvAE on 10 s medians (``conv_ae_ds``, k = 10): window 60 steps = 10 min, training
             stride 1 step, threshold window 24 h and fine-tuning block 6 h in steps; scores are
             spread back to seconds, metrics at 1 s.
* ``masked`` MaskedConvAE, 8 channel groups, 1 s (``conv_ae_ds --model masked --k 1``).
* ``aug``    ConvAE trained with ``WindowAugment`` at its default strengths (``conv_ae_augment``):
             offset 0.03, gain 0.05, noise 0.01, stretch 0.10, p 0.5. ``--aug-offset 0.15
             --aug-gain 0.10 --name aug15`` gives the stronger aug15 version.

Scoring for all: per-channel errors, median floor c = 0.3, max over channels, online fine-tuning.

    python -m experiments.conv_ae_wadi_variants --version ds --seeds 0 1 2
    python -m experiments.conv_ae_wadi_variants --version masked --seeds 0 1 2
    python -m experiments.conv_ae_wadi_variants --version aug --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_central_dev import FLOOR_C, pick_channels
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_ds import downsample, to_seconds
from experiments.conv_ae_wadi import load
from experiments.conv_ae_winners import metrics
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.data_loaders.wadi import ATTACKS
from src.eval.adaptive import DAY_S
from src.eval.recovery import alarms
from src.models import WindowAugment, sensor_errors, train_ae
from src.models.masked_conv_ae import build_model
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_wadi_variants")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=["ds", "masked", "aug"], required=True)
    p.add_argument("--npz", default="data/processed/wadi_scaled.npz")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--k", type=int, default=10, help="ds: seconds per step")
    p.add_argument("--groups", type=int, default=8, help="masked: channel groups")
    p.add_argument("--aug-offset", type=float, default=0.03)
    p.add_argument("--aug-gain", type=float, default=0.05)
    p.add_argument("--name", default=None, help="tag for files (default: the version)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    k = a.k if a.version == "ds" else 1
    tag = a.name or (f"ds_k{k}" if a.version == "ds" else f"masked_g{a.groups}" if a.version == "masked" else "aug")
    stride = max(1, TRAIN_STRIDE // k)
    update_every, day = 6 * 3_600 // k, DAY_S // k
    (a.out / "outputs").mkdir(parents=True, exist_ok=True)

    d = load(a.npz)
    cols = pick_channels(d, "D1m")
    feats = list(np.array(d["features"])[cols])
    x_train = d["train"][:, cols]
    tr, va, at = (downsample(d[s][:, cols], k) for s in ("train", "val", "attack"))
    y = np.asarray(d["attack_labels"])
    g = np.full(len(y), "W1")
    train_w = make_windows(tr, WINDOW, stride)
    print(f"{tag}: {len(cols)} channels, k = {k} s, window {WINDOW * k} s, {len(train_w)} training windows",
          flush=True)

    for seed in a.seeds:
        runs = a.out / f"runs_{tag}_seed{seed}.csv"
        if runs.exists():
            continue
        t0 = time.perf_counter()
        wpath = a.out / "outputs" / f"wadi_{tag}_seed{seed}.pt"
        torch.manual_seed(seed)
        net = build_model(feats, WINDOW, kind="masked" if a.version == "masked" else "conv", groups=a.groups)
        if wpath.exists():
            net.load_state_dict(torch.load(wpath, map_location="cpu"))
        else:
            aug = WindowAugment(feats, x_train, offset=a.aug_offset, gain=a.aug_gain, seed=seed) \
                if a.version == "aug" else None
            train_ae(net, train_w, epochs=a.epochs, weight_avg="swa", seed=seed, device="cpu",
                     verbose=False, augment=aug)
            torch.save(net.state_dict(), wpath)
        val_err = np.full((len(va), len(cols)), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(net, make_windows(va, WINDOW, EVAL_STRIDE), device="cpu")
        with median_floor(plant_floor(val_err, FLOOR_C)):
            o = stream_scores(net, [at], val_err, seed=seed, device="cpu", verbose=False, train_windows=train_w,
                              threshold_window=day, update_every=update_every, finetune_stride=stride)
        s = to_seconds(o["scores"][0] / o["thresholds"][0], len(at), len(y), k)
        row = {"version": tag, "k": k, "seed": seed, **metrics(s, y, g, ["W1"])}
        pd.DataFrame([row]).to_csv(runs, index=False)
        np.savez_compressed(a.out / f"scores_{tag}_seed{seed}.npz", scores=s, labels=y)
        al = alarms(s)
        e = np.flatnonzero(np.diff(np.r_[0, y.astype(int), 0]))
        pd.DataFrame([{"seed": seed, "attack": aid, "length_s": f - b, "alarmed_s": int(al[b:f].sum())}
                      for aid, b, f in zip([x[0] for x in ATTACKS], e[::2], e[1::2])]).to_csv(
            a.out / f"attacks_{tag}_seed{seed}.csv", index=False)
        print(f"  seed {seed}: F1 {row['raw_f1']:.3f} P {row['precision']:.3f} R {row['recall']:.3f} "
              f"FPR {row['fpr']:.2%} AUROC {row['auroc']:.3f} AUPRC {row['auprc']:.3f} "
              f"attacks {row['attacks']}/{row['n_attacks']} (grace {row['attacks_late']}) "
              f"false ev/day {row['false_events_per_day']:.1f}  [{time.perf_counter() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
