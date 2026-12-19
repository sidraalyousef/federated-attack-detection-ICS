"""Train the centralized version-2 ConvAE on SWaT with augmented normal windows (drift fix 1).

Same model and data as version 2 (ConvAE + SWA, 60 s window, D1m channels = D1 on SWaT, 20
epochs); the only change is ``train_ae(..., augment=WindowAugment(...))``. Augmentation is only
used while training. Scoring, thresholds and online fine-tuning are the version-2 code, run by
the existing scripts on the saved weights:

    # 1) train (seeds 0-2, default strengths)
    python -m experiments.conv_ae_augment --seeds 0 1 2

    # 2) SWaT C1 (dev client), same scoring as conv_ae_central_dev
    python -m experiments.conv_ae_central_dev --data swat --channels D1m --tag _aug ^
        --weights "experiments/conv_ae_augment/outputs/swat_aug_seed{seed}.pt" --out experiments/conv_ae_augment

    # 3) SWaT C2-C5, same streaming as conv_ae_central_final
    python -m experiments.conv_ae_central_final --data swat ^
        --weights "experiments/conv_ae_augment/outputs/swat_aug_seed{seed}.pt" --out experiments/conv_ae_augment

Compare with the version-2 rows (``conv_ae_central_dev/runs_swat_*.csv`` and
``conv_ae_central_final/runs_swat.csv``). Use ``--name`` to keep variants apart, e.g.
``--name aug_noStretch --stretch 0``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_central_dev import dev_data, pick_channels
from src.data_loaders.preprocessing import WINDOW
from src.models import ConvAE, WindowAugment, train_ae

OUT = Path("experiments/conv_ae_augment")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--path", default="data/raw/swat", help="SWaT raw folder")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--offset", type=float, default=0.03, help="level shift, fraction of range")
    p.add_argument("--gain", type=float, default=0.05, help="gain change, e.g. 0.05 = +-5%%")
    p.add_argument("--noise", type=float, default=0.01, help="Gaussian noise std (scaled units)")
    p.add_argument("--stretch", type=float, default=0.10, help="time stretch, e.g. 0.1 = +-10%%")
    p.add_argument("--p", type=float, default=0.5, help="probability of each change per window")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--name", default="aug", help="weights are saved as swat_<name>_seed<N>.pt")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    d, _, windows = dev_data("swat", a.path)
    cols = pick_channels(d, "D1m")
    x_train = d["train"][:, cols]
    feats = list(np.array(d["features"])[cols])
    train_w = windows(x_train)
    out = a.out / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    for seed in a.seeds:
        aug = WindowAugment(feats, x_train, offset=a.offset, gain=a.gain, noise=a.noise,
                            stretch=a.stretch, p=a.p, seed=seed)
        print(f"seed {seed}: {len(cols)} channels, {len(train_w)} windows, {aug.describe()}", flush=True)
        torch.manual_seed(seed)
        net = ConvAE(n_features=len(cols), window=WINDOW)
        t0 = time.perf_counter()
        hist = train_ae(net, train_w, epochs=a.epochs, weight_avg="swa", seed=seed, device="cpu",
                        verbose=True, augment=aug)
        path = out / f"swat_{a.name}_seed{seed}.pt"
        torch.save(net.state_dict(), path)
        (out / f"swat_{a.name}_seed{seed}.json").write_text(json.dumps(
            {"seed": seed, "augment": aug.describe(), "epochs": a.epochs,
             "train_loss_last": hist[-1]["train_loss"], "seconds": round(time.perf_counter() - t0)},
            indent=2))
        print(f"seed {seed}: saved {path} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
