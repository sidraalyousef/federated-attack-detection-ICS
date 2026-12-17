"""HAI 23.05 test of the frozen SWaT recipe: local-only and centralized (diffc_psb + SWA, D1).

The recipe was frozen on SWaT (``experiments/conv_ae_diffc_flower/RESULTS.md``) and
is run here once, unchanged; see ``experiments/conv_ae_diffc_hai/FREEZE.md``.
Clients are the 4 HAI training recordings H1-H4 (``split_hai_clients``): H1 is
tested on test1, H2-H4 on three equal consecutive pieces of test2. Each client is
one unbroken stretch of seconds, so the SWaT functions (``train_local``,
``make_windows``) are used as they are. Only the centralized model, trained on
all 4 recordings at once, needs segment-safe windows (``make_segment_windows``).

Settings (same meaning as ``experiments.conv_ae_diffc_local``):

* default: local-only, every client trains its own model (20 epochs, SWA 11-20);
* ``--centralized``: one model on all training windows, then every client streams
  its own test piece from those weights with its own validation slice
  ("Centralized client-val"). Saves ``central_swa.pt``;
* ``--continuous``: reference row, one plant-wide monitor. The centralized model
  (``--central-weights`` = a ``central_swa.pt`` from a ``--centralized`` run of
  the same seed, or trained here if not given) fits the alarm rule on all 4
  validation tails and streams test1 and test2 as two separate calls, each from a
  fresh copy of the weights (the files are 3.7 days apart).

Every run saves the alarm threshold (``factor``) and the per-6 h-block log
(``updates``: alarm rate, fine-tuned or not) of each stream in its results, so a
slow rolling-median start can be told apart from a weak model.

Run from the repo root:

    python -m experiments.conv_ae_diffc_hai --epochs 2 --no-register        # quick check
    python -m experiments.conv_ae_diffc_hai --seed 0                        # local-only
    python -m experiments.conv_ae_diffc_hai --centralized --seed 0
    python -m experiments.conv_ae_diffc_hai --continuous --seed 0 \\
        --central-weights experiments/conv_ae_diffc_hai/outputs/<run>/central_swa.pt
    python -m experiments.conv_ae_diffc_hai --seed 0 --scaler client        # own scaler per client
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_diffc_local import train_local
from experiments.conv_ae_winners import metrics
from src.data_loaders.channel_profile import diff_rule_channels, frame
from src.data_loaders.client_scaler import add_scaler_arg, apply_scaler, scaler_tag
from src.data_loaders.clients import points_from_clients
from src.data_loaders.differences import LAG
from src.data_loaders.hai import (
    add_differences_hai,
    make_segment_windows,
    prepare_hai,
    select_test,
)
from src.data_loaders.hai_clients import HAI_SPLITS, split_hai_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.models import ConvAE, score_windows, sensor_errors, train_ae
from src.models.online import stream_scores
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_hai"
DIFF_RULE = "D1"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-dir", default="data/raw/hai")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--centralized", action="store_true",
                   help="one centralized model, each client's test piece streamed from it")
    p.add_argument("--continuous", action="store_true",
                   help="centralized reference: test1 and test2 streamed whole, all val tails")
    p.add_argument("--central-weights", type=Path, default=None,
                   help="--continuous: central_swa.pt of a --centralized run (same seed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=3, help="torch CPU threads (0 = torch default)")
    p.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    add_scaler_arg(p)
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    a = p.parse_args()
    if a.epochs < 2:
        p.error("--epochs must be at least 2 (SWA needs a second half)")
    if a.centralized and a.continuous:
        p.error("pick one of --centralized / --continuous")
    if a.scaler == "client" and (a.centralized or a.continuous):
        p.error("--scaler client is for local-only (a centralized model uses pooled data)")
    if a.central_weights and not a.continuous:
        p.error("--central-weights is for --continuous")
    return a


def run_name(centralized: bool = False, continuous: bool = False) -> str:
    if continuous:
        return f"HAI Centralized continuous diffc_psb SWA {DIFF_RULE}"
    who = "Centralized client-val" if centralized else "Local-only"
    return f"HAI {who} diffc_psb SWA {DIFF_RULE} time-4"


def load_hai_d1(raw_dir) -> dict:
    """``prepare_hai`` + lag-10 difference channels of the D1 rule, computed inside
    each segment. (Never ``conv_ae_winners.data_for``: SWaT's ``add_differences``
    would take differences across the gaps between recordings.)"""
    d0 = prepare_hai(raw_dir)
    return add_differences_hai(d0, LAG, only=diff_rule_channels(frame(d0, "train"), DIFF_RULE))


def stream_info(out: dict) -> dict:
    """What ``stream_scores`` decided, for the registry: threshold and block log."""
    return {"factor": float(out["factor"]), "updates": out["updates"]}


def stream_hai_client(state, client, args, run) -> tuple[np.ndarray, dict]:
    """``conv_ae_diffc_fedavg.stream_client`` that also returns ``stream_info``."""
    name = client["name"]
    n_features = client["train"].shape[1]
    model = ConvAE(n_features=n_features, window=WINDOW)
    model.load_state_dict(state)
    val_err = np.full((len(client["val"]), n_features), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(
        model, make_windows(client["val"], WINDOW, EVAL_STRIDE), device=args.device)

    def on_update(row):
        run.logger.info(f"{name}  seconds {row['start']}-{row['end']}  "
                        f"alarms {row['alarm_rate']:.1%}" + ("  fine-tuned" if row.get("updated") else ""))

    out = stream_scores(model, [client["attack"]], val_err,
                        train_windows=make_windows(client["train"], WINDOW, TRAIN_STRIDE),
                        finetune=not args.no_finetune, seed=args.seed, device=args.device,
                        verbose=False, on_update=on_update)
    torch.save(model.state_dict(), run.dir / f"{name}_after_stream.pt")
    return ratio_to_threshold(out["scores"][0], out["thresholds"][0]), stream_info(out)


def train_central_hai(d, args, run) -> ConvAE:
    """``train_central`` of ``conv_ae_diffc_local`` with segment-safe windows."""
    torch.manual_seed(args.seed)
    model = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
    history = train_ae(model, make_segment_windows(d["train"], d["train_segments"], WINDOW, TRAIN_STRIDE),
                       epochs=args.epochs, weight_avg="swa", seed=args.seed, device=args.device,
                       verbose=False)
    val_w = make_segment_windows(d["val"], d["val_segments"], WINDOW, 10)
    val = float(score_windows(model, val_w, device=args.device).mean())
    run.log_metrics(args.epochs, {"central/train_loss": history[-1]["train_loss"],
                                  "central/val_loss": val})
    run.logger.info(f"centralized  train {history[-1]['train_loss']:.6f}  val {val:.6f}")
    torch.save(model.state_dict(), run.dir / "central_swa.pt")
    return model


def report_hai(clients, ratios, step: int, run) -> dict:
    """Metrics per client and for test1 / test2 / combined (SWaT's ``metrics``)."""
    per_client = {}
    for r, c in zip(ratios, clients):
        s, y, g = points_from_clients([r], [c])
        per_client[c["name"]] = m = metrics(s, y, g, [c["name"]])
        run.log_metrics(step, scalars(m, f"test/{c['name']}/"))
        run.logger.info(f"{c['name']}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    scores, labels, groups = points_from_clients(ratios, clients)
    np.savez_compressed(run.dir / "scores.npz", scores=scores.astype(np.float32),
                        labels=labels, groups=groups)
    splits = {k: v for k, v in HAI_SPLITS.items() if set(v) <= {c["name"] for c in clients}}
    by_split = {k: metrics(scores, labels, groups, v) for k, v in splits.items()}
    for k, m in by_split.items():
        run.log_metrics(step, scalars(m, f"test/{k}/"))
        run.logger.info(f"{k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    return {"pooled": pooled_evaluate(scores, labels, groups, 1.0),
            "splits": by_split, "per_client": per_client}


def stream_continuous(state, d, args, run) -> tuple[list[dict], list[np.ndarray], dict]:
    """Centralized reference: alarm rule fitted on all 4 validation tails, test1 and
    test2 each streamed whole from a fresh copy of ``state``."""
    n_features = d["train"].shape[1]
    model = ConvAE(n_features=n_features, window=WINDOW)
    model.load_state_dict(state)
    vw = make_segment_windows(d["val"], d["val_segments"], WINDOW, EVAL_STRIDE)
    val_err = np.full((len(d["val"]), n_features), np.nan)
    val_err[vw.end_rows] = sensor_errors(model, vw, device=args.device)
    train_w = make_segment_windows(d["train"], d["train_segments"], WINDOW, TRAIN_STRIDE)
    tests, ratios, info = [], [], {}
    for name in d["test_names"]:
        t = select_test(d, name)
        model.load_state_dict(state)                     # fresh weights for each file
        out = stream_scores(model, [t["attack"]], val_err, train_windows=train_w,
                            finetune=not args.no_finetune, seed=args.seed, device=args.device,
                            verbose=False, on_update=lambda row, n=name: run.logger.info(
                                f"{n}  seconds {row['start']}-{row['end']}  alarms {row['alarm_rate']:.1%}"
                                + ("  fine-tuned" if row.get("updated") else "")))
        tests.append({"name": name, "attack": t["attack"], "attack_labels": t["attack_labels"]})
        ratios.append(ratio_to_threshold(out["scores"][0], out["thresholds"][0]))
        info[name] = stream_info(out)
    return tests, ratios, info


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
        omp = os.environ.get("OMP_NUM_THREADS")
        if omp != str(args.threads):
            print(f"WARNING: OMP_NUM_THREADS={omp}, --threads {args.threads}: set both to the "
                  "same value for reproducible numbers", flush=True)
    print("Loading and preprocessing HAI ...", flush=True)
    d = load_hai_d1(args.raw_dir)
    clients = split_hai_clients(d)
    clients = apply_scaler(clients, d, args.scaler)
    name = run_name(args.centralized, args.continuous) + scaler_tag(args.scaler)
    config = {"name": name, "dataset": "HAI 23.05", "model": "ConvAE", "split": "time",
              "n_clients": len(clients), "client_names": [c["name"] for c in clients],
              "client_rows": {c["name"]: {k: len(c[k]) for k in ("train", "val", "attack")}
                              for c in clients},
              "n_sensors": int(d["train"].shape[1]), "diff_rule": DIFF_RULE,
              "dropped_constant": d["dropped_constant"], "epochs": args.epochs,
              "swa": "second half of the epochs" + ("" if args.centralized or args.continuous
                                                    else ", per client"),
              "finetune": not args.no_finetune,
              "alarm_rule": "psb, fitted on all 4 validation tails" if args.continuous
              else "psb, fitted per client on its own validation data",
              "strategy": "centralized, continuous per test file" if args.continuous
              else "centralized, streamed per client like FedAvg" if args.centralized
              else "local-only",
              "central_weights": str(args.central_weights) if args.central_weights else None,
              "scaler": args.scaler, "seed": args.seed, "device": args.device, "threads": torch.get_num_threads(),
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        if args.continuous:
            if args.central_weights:
                state = torch.load(args.central_weights, map_location="cpu")
                run.logger.info(f"training skipped: weights from {args.central_weights}")
            else:
                state = train_central_hai(d, args, run).state_dict()
            tests, ratios, info = stream_continuous(state, d, args, run)
            scores, labels, groups = points_from_clients(ratios, tests)
            np.savez_compressed(run.dir / "scores.npz", scores=scores.astype(np.float32),
                                labels=labels, groups=groups)
            by_split = {"test1": metrics(scores, labels, groups, ["test1"]),
                        "test2": metrics(scores, labels, groups, ["test2"]),
                        "combined": metrics(scores, labels, groups, ["test1", "test2"])}
            for k, m in by_split.items():
                run.log_metrics(args.epochs, scalars(m, f"test/{k}/"))
                run.logger.info(f"{k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}")
            run.finish({"splits": by_split, "stream": info})
            return
        ratios, info = [], {}
        if args.centralized:
            state = train_central_hai(d, args, run).state_dict()
        for c in clients:
            if not args.centralized:
                state = train_local(c, args, run).state_dict()
            r, info[c["name"]] = stream_hai_client(state, c, args, run)
            ratios.append(r)
        run.finish({"stream": info, **report_hai(clients, ratios, args.epochs, run)})


if __name__ == "__main__":
    main()
