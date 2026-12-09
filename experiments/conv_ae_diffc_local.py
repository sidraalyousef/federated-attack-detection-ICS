"""diffc_psb + SWA trained local-only: every time client trains its own model, nothing is shared.

The no-federation baseline for ``experiments.conv_ae_diffc_fedavg``. Everything is the
same as there except training:

* Each client trains its own ``ConvAE(n_channels)`` from scratch on its own normal
  windows (same seed for every client's starting weights, as in FedAvg where all
  clients start from one model).
* Compute matches FedAvg: ``--epochs`` defaults to 20 (= 20 rounds x 1 local epoch).
  SWA over the second half of the epochs, like the server-side SWA in FedAvg.
* Alarm rule, online fine-tuning, data, channels and metrics are the FedAvg script's
  own functions (``load_data``, ``stream_client``), so the two runs differ only in
  where the weights come from.

Run from the repo root:

    python -m experiments.conv_ae_diffc_local --epochs 2 --no-register   # quick check
    python -m experiments.conv_ae_diffc_local --seed 0                   # full run
    python -m experiments.conv_ae_diffc_local --seed 0 --diff-rule D1    # name-free channels
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_diffc_fedavg import load_data, stream_client
from experiments.conv_ae_winners import SPLITS, metrics
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    TRAIN_STRIDE,
    WINDOW,
    make_windows,
)
from src.eval import evaluate
from src.eval.federated import pooled_evaluate
from src.federated.fedavg import client_seed
from src.models import ConvAE, score_windows, train_ae
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_local"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--clients", type=int, default=5, choices=(3, 5))
    p.add_argument("--epochs", type=int, default=20,
                   help="epochs per client (20 = FedAvg's 20 rounds x 1 local epoch)")
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--diff-rule", default="S2", choices=["S2", "D1", "D2"],
                   help="difference channels, as in conv_ae_diffc_fedavg")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    a = p.parse_args()
    if a.epochs < 2:
        p.error("--epochs must be at least 2 (SWA needs a second half)")
    return a


def run_name(n_clients: int, rule: str = "S2") -> str:
    return f"Local-only diffc_psb SWA {'' if rule == 'S2' else rule + ' '}time-{n_clients}"


def train_local(client, args, run) -> ConvAE:
    """One client's own model: trained on its normal train windows only."""
    torch.manual_seed(args.seed)  # same starting weights for every client, as in FedAvg
    n_features = client["train"].shape[1]
    model = ConvAE(n_features=n_features, window=WINDOW)
    train_w = make_windows(client["train"], WINDOW, TRAIN_STRIDE)
    val_w = make_windows(client["val"], WINDOW, EVAL_STRIDE)
    history = train_ae(model, train_w, epochs=args.epochs, weight_avg="swa",
                       seed=client_seed(args.seed, 0), device=args.device, verbose=False)
    val = float(score_windows(model, val_w[::10], device=args.device).mean())
    run.log_metrics(args.epochs, {f"local/train_loss/{client['name']}": history[-1]["train_loss"],
                                  f"local/val_loss/{client['name']}": val})
    run.logger.info(f"{client['name']}  train {history[-1]['train_loss']:.6f}  val {val:.6f}")
    return model


def report(clients, ratios, n_clients: int, step: int, run) -> dict:
    """Metrics per client and per split from each client's streamed scores.

    Same numbers as the end of ``conv_ae_diffc_fedavg.main``; also used by
    ``conv_ae_diffc_flower``. Saves ``scores.npz`` and returns the results dict.
    """
    per_client = {}
    for r, c in zip(ratios, clients):
        s, y, g = points_from_clients([r], [c])
        if y.any():
            m = metrics(s, y, g, [c["name"]])
        else:  # no attacks (C4): only false alarms mean anything
            res = evaluate(s, y, 1.0)
            m = {"fpr": res["fpr"], "n_false_alarms": res["n_false_alarms"]}
        per_client[c["name"]] = m
        run.log_metrics(step, scalars(m, f"test/{c['name']}/"))
        run.logger.info(f"{c['name']} done: " + ", ".join(
            f"{k} {v:.3f}" for k, v in scalars(m).items() if k in ("raw_f1", "fpr", "attacks")))

    scores, labels, groups = points_from_clients(ratios, clients)
    np.savez_compressed(run.dir / "scores.npz", scores=scores.astype(np.float32),
                        labels=labels, groups=groups)
    splits = SPLITS if n_clients == 5 else {"whole file": [c["name"] for c in clients]}
    by_split = {k: metrics(scores, labels, groups, v) for k, v in splits.items()}
    for k, m in by_split.items():
        tag = k.split(" ")[0]
        run.log_metrics(step, scalars(m, f"test/{tag}/"))
        run.logger.info(f"{k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    return {"pooled": pooled_evaluate(scores, labels, groups, 1.0),
            "splits": by_split, "per_client": per_client}


def main():
    args = parse_args()
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    clients = split_clients(d, n_clients=args.clients)
    name = run_name(args.clients, args.diff_rule)
    config = {"name": name, "model": "ConvAE", "split": "time", "n_clients": args.clients,
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "epochs": args.epochs, "swa": "per client, second half of the epochs",
              "finetune": not args.no_finetune, "alarm_rule": "psb, fitted per client",
              "strategy": "local-only", "seed": args.seed, "device": args.device,
              "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        ratios = []
        for c in clients:
            model = train_local(c, args, run)
            ratios.append(stream_client(model.state_dict(), c, args, run))
        run.finish(report(clients, ratios, args.clients, args.epochs, run))


if __name__ == "__main__":
    main()
