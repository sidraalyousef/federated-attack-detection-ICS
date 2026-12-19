"""Held-back check of centralized version 2 on SWaT C2-C5 and HAI test2. Run ONCE per seed.

Setup fixed in ``conv_ae_central_dev/NOTES.md`` ("Selected setup for version 2"): window 60 s,
D1m differences, median floor c = 0.3, max over channels, no smoothing. Nothing is chosen here.
Not a clean test: both sets were scored with other versions earlier in the project.

* SWaT: one model streamed through C1-C5 in order (as in ``conv_ae_winners``), C2-C5 reported.
* HAI: the centralized model, each of H2, H3, H4 with its own validation slice and stream.

    python -m experiments.conv_ae_central_final --data swat --weights "<dir>/diffc_D1_seed{seed}.pt"
    python -m experiments.conv_ae_central_final --data hai --weights "<dir>/hai_D1m_seed{seed}.pt"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_central_dev import FLOOR_C, pick_channels
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_winners import metrics
from src.data_loaders.clients import points_from_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import ratio_to_threshold
from src.eval.recovery import alarms
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_central_final")


def load(data, path):
    """``(D1 dict, list of streams)``; a stream is (clients in order, train, val)."""
    if data == "swat":
        from experiments.conv_ae_winners import data_for
        from src.data_loaders.clients import split_clients
        from src.data_loaders.preprocessing import prepare_swat
        d = data_for("diffc", prepare_swat(path), rule="D1")
        return d, [(split_clients(d, n_clients=5), d["train"], d["val"])]
    from experiments.conv_ae_diffc_hai_floor import load as load_hai
    from src.data_loaders.hai_clients import split_hai_clients
    d = load_hai(path)
    return d, [([c], c["train"], c["val"]) for c in split_hai_clients(d)[1:]]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=["swat", "hai"], required=True)
    p.add_argument("--path", default=None)
    p.add_argument("--weights", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    d, streams = load(a.data, a.path or ("data/raw/swat" if a.data == "swat" else "data/processed/hai_scaled.npz"))
    cols = pick_channels(d, "D1m")
    held = ["C2", "C3", "C4", "C5"] if a.data == "swat" else ["H2", "H3", "H4"]
    print(f"{a.data}: {len(cols)} channels", flush=True)
    for seed in a.seeds:
        path = a.out / f"runs_{a.data}_seed{seed}.csv"
        if path.exists():
            continue
        state = torch.load(a.weights.format(seed=seed), map_location="cpu")
        ratios, clients = [], []
        for cs, train, val in streams:
            net = ConvAE(n_features=len(cols), window=WINDOW)
            net.load_state_dict(state)
            val_err = np.full((len(val), len(cols)), np.nan)
            val_err[WINDOW - 1:] = sensor_errors(net, make_windows(val[:, cols], WINDOW, EVAL_STRIDE), device="cpu")
            with median_floor(plant_floor(val_err, FLOOR_C)):
                o = stream_scores(net, [c["attack"][:, cols] for c in cs], val_err, seed=seed, device="cpu",
                                  train_windows=make_windows(train[:, cols], WINDOW, TRAIN_STRIDE), verbose=False)
            ratios += [ratio_to_threshold(s, t) for s, t in zip(o["scores"], o["thresholds"])]
            clients += cs
        s, y, g = points_from_clients(ratios, clients)
        rows = [{"data": a.data, "seed": seed, "split": k, **metrics(s, y, g, v)}
                for k, v in {"held-back": held, **{h: [h] for h in held}}.items()]
        pd.DataFrame(rows).to_csv(path, index=False)
        # per attack: seconds covered by an alarm
        al, att = alarms(s), []
        for h in held:
            m = g == h
            yy, aa = y[m].astype(int), al[m]
            e = np.flatnonzero(np.diff(np.r_[0, yy, 0]))
            att += [{"data": a.data, "seed": seed, "client": h, "start_s": b, "length_s": f - b,
                     "alarmed_s": int(aa[b:f].sum())} for b, f in zip(e[::2], e[1::2])]
        pd.DataFrame(att).to_csv(a.out / f"attacks_{a.data}_seed{seed}.csv", index=False)
        r = rows[0]
        print(f"  seed {seed}: F1 {r['raw_f1']:.3f} FPR {r['fpr']:.2%} AUROC {r['auroc']:.3f} "
              f"attacks {r['attacks']}/{r['n_attacks']}", flush=True)


if __name__ == "__main__":
    main()
