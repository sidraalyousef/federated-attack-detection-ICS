"""The LSTM-AE versions of the two ConvAE models we keep (``experiments/CONV_AE.md``).

* ``psb``   : psb_online. LSTMAE on the 43 sensors, plain training.
* ``diffc`` : diffc_psb + SWA. LSTMAE on the 43 sensors + 12 rate-of-change channels
              (lag-10 differences of the LIT and FIT sensors), trained with stochastic
              weight averaging of epochs 11-20.

Everything except the network is shared with ``experiments/conv_ae_winners.py``: the same
input channels (``data_for``), the psb alarm rule with online fine-tuning every 6 h
(``src.models.online.stream_scores``), the same metrics and the same protocol (client C1 =
development, C2-C5 = held-out test, mean ± std over seeds). Only ``ConvAE`` is swapped for
``LSTMAE``, so the rows line up with the ConvAE ones.

No setting was tuned for the LSTM here: the model size is the LSTM baseline (hidden 64,
latent 16, as in ``lstm_ae_centralized``) and the training settings are the ConvAE ones
(20 epochs, Adam 1e-3, batch 256). ``--hidden`` / ``--latent`` change the size (the tuning
run picked hidden 128 / latent 32 by validation loss; see ``experiments/lstm_ae_tuning``).

Run from the repo root (one model x seed takes about 30-60 min on a laptop CPU):

    python -m experiments.lstm_ae_winners                          # both models, seeds 0 1 2
    python -m experiments.lstm_ae_winners --models diffc --seeds 0 # one run
    python -m experiments.lstm_ae_winners --out <dir> --seeds 1    # runs can be split over folders

Outputs (gitignored): ``experiments/lstm_ae_winners/outputs/``: ``runs.csv`` (one row per
model x seed x split), ``summary.csv`` (mean ± std), ``scores/<model>_seed<k>.npz``,
``weights/<model>_seed<k>.pt``, ``history/<model>_seed<k>.csv``.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_winners import MODELS, SPLITS, data_for, metrics
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import random_scores
from src.eval.adaptive import ratio_to_threshold
from src.models import LSTMAE, sensor_errors, train_ae
from src.models.online import stream_scores

OUT_DIR = Path("experiments/lstm_ae_winners/outputs")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    return p.parse_args()


def get_model(model: str, d: dict, train_w, seed: int, args) -> LSTMAE:
    torch.manual_seed(seed)
    net = LSTMAE(n_features=d["train"].shape[1], window=WINDOW,
                 hidden=args.hidden, latent=args.latent)
    cache = args.out / "weights" / f"{model}_seed{seed}.pt"
    if cache.exists():
        net.load_state_dict(torch.load(cache, map_location="cpu"))
        print(f"  {model} seed {seed}: loaded {cache}", flush=True)
        return net
    t0 = time.perf_counter()
    print(f"  {model} seed {seed}: training {args.epochs} epochs ...", flush=True)
    history = train_ae(net, train_w, epochs=args.epochs, seed=seed, device=args.device,
                       verbose=False, weight_avg=MODELS[model][1],
                       val_windows=make_windows(d["val"], stride=EVAL_STRIDE)[::10])
    for sub in ("weights", "history"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), cache)
    pd.DataFrame(history).to_csv(args.out / "history" / f"{model}_seed{seed}.csv", index=False)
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


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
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
                rows.append({"model": f"lstm_{model}", "seed": seed, "split": split,
                             **metrics(s, y, g, clients)})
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
