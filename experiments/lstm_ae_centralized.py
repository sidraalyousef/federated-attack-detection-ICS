"""Centralized LSTM-AE baseline on SWaT, scored on the federated client slices.

Same pipeline as ``conv_ae_centralized`` with the model swapped, so the two
baselines can be compared row for row:

1. ``prepare_swat`` -> ``split_clients`` (5 clients by default).
2. Train on ``make_windows(d["train"])`` (stride 10).
3. Threshold: score the validation windows (stride 1), map them to seconds,
   ``threshold_from_normal`` (99th percentile).
4. Score each client's attack windows (stride 1) ->
   ``points_from_clients`` -> ``evaluate_groups``.
5. Sanity check: a ``random_scores`` row, thresholded with the same rule on
   random validation scores and evaluated on the same seconds.

Run from the repo root:

    python -m experiments.lstm_ae_centralized                              # defaults
    python -m experiments.lstm_ae_centralized --epochs 2 --no-register     # quick check
    python -m experiments.lstm_ae_centralized --drop-drifting

Every run gets its own folder ``experiments/lstm_ae_centralized/outputs/<run_id>/``
(gitignored; ``--out`` sets the base folder) with config.json, metrics.csv,
results.json, run.log, TensorBoard files (``tb/``), model weights, training
history, per-second scores (so the tables can be rebuilt without retraining),
per-client tables and the comparison table. The run name says which sensors
were used (``LSTMAE centralized`` / ``LSTMAE centralized drop-drifting``). A
small summary goes to ``experiments/registry/<run_id>.json`` (commit it;
``--no-register`` skips it).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loaders.clients import client_windows, points_from_clients, split_clients, summary
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    EXCLUDE,
    WINDOW,
    make_windows,
    prepare_swat,
)
from src.eval import (
    evaluate_groups,
    random_scores,
    summary_row,
    threshold_from_normal,
    window_scores_to_points,
)
from src.eval.federated import client_summary, client_table, compare_settings, pooled_evaluate
from experiments.conv_ae_centralized import final_results, oracle_raw_f1
from src.models import LSTMAE, score_windows, train_ae
from src.tracking import scalars, start_run

OUT_DIR = Path("experiments/lstm_ae_centralized/outputs")
# Analyser sensors that drift in the attack file (see PREPROCESSING.md).
DRIFTING = ("AIT201", "AIT203", "AIT402", "AIT502")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--n-clients", type=int, default=5, choices=(3, 5))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64, help="LSTM hidden size")
    p.add_argument("--latent", type=int, default=16, help="bottleneck size")
    p.add_argument("--layers", type=int, default=1, help="stacked LSTM layers")
    p.add_argument("--q", type=float, default=99.0, help="threshold percentile on validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    p.add_argument("--drop-drifting", action="store_true",
                   help=f"also drop the drifting analysers {', '.join(DRIFTING)}")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="extra sensors to drop (on top of P201/P403)")
    p.add_argument("--out", type=Path, default=OUT_DIR,
                   help="base folder; each run gets its own subfolder")
    p.add_argument("--no-register", action="store_true",
                   help="do not write a registry file (quick checks)")
    return p.parse_args()


def run_name(drop_drifting: bool, extra_exclude=()) -> str:
    """Run name; tells the default and ``--drop-drifting`` runs apart."""
    name = "LSTMAE centralized"
    if drop_drifting:
        name += " drop-drifting"
    if extra_exclude:
        name += " exclude " + " ".join(extra_exclude)
    return name


def main():
    args = parse_args()
    exclude = tuple(dict.fromkeys(
        [*EXCLUDE, *(DRIFTING if args.drop_drifting else ()), *args.exclude]))
    name = run_name(args.drop_drifting, args.exclude)
    config = {"name": name, "model": "LSTMAE", "split": "time", "n_clients": args.n_clients,
              "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
              "hidden": args.hidden, "latent": args.latent, "layers": args.layers,
              "q": args.q, "seed": args.seed, "device": args.device,
              "drop_drifting": args.drop_drifting, "exclude": list(args.exclude),
              "excluded_sensors": list(exclude), "raw_dir": args.raw_dir}
    with start_run("lstm_ae_centralized", name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        _main(args, exclude, name, run)


def _main(args, exclude, name, run):
    out = run.dir
    say = run.logger.info
    t0 = time.perf_counter()

    # 1. Data
    say("Loading and preprocessing SWaT ...")
    d = prepare_swat(args.raw_dir, exclude=exclude)
    say(f"{len(d['features'])} sensors kept; excluded: {', '.join(d['excluded'])}")
    clients = split_clients(d, n_clients=args.n_clients)
    say(f"{summary(clients)}\n")

    train_w = make_windows(d["train"])                      # stride 10
    val_w = make_windows(d["val"], stride=EVAL_STRIDE)      # stride 1
    say(f"train windows {train_w.shape}, val windows {val_w.shape}")

    # 2. Train
    torch.manual_seed(args.seed)
    model = LSTMAE(n_features=d["train"].shape[1], window=WINDOW, hidden=args.hidden,
                   latent=args.latent, num_layers=args.layers)
    n_params = sum(p.numel() for p in model.parameters())
    say(f"LSTMAE: {n_params:,} parameters")
    history = train_ae(model, train_w, epochs=args.epochs, batch_size=args.batch_size,
                       lr=args.lr, val_windows=val_w[::10], device=args.device,
                       seed=args.seed, verbose=False, on_epoch=run.epoch_logger())
    torch.save(model.state_dict(), out / "lstm_ae.pt")

    # 3. Threshold from normal validation data (no test labels)
    val_pts = window_scores_to_points(score_windows(model, val_w, device=args.device),
                                      len(d["val"]), WINDOW)
    thr = threshold_from_normal(val_pts, method="percentile", q=args.q)
    say(f"\nthreshold (q={args.q}) = {thr:.6g}")

    # 4. Score each client's attack windows
    test_ws = [score_windows(model, client_windows(c)["attack"], device=args.device)
               for c in clients]
    scores, labels, groups = points_from_clients(test_ws, clients)
    res_model = evaluate_groups(scores, labels, groups, thr)

    # 5. Random baseline on the same seconds, same threshold rule
    rnd = random_scores(len(scores), seed=args.seed)
    rnd[np.isnan(scores)] = np.nan
    thr_rnd = threshold_from_normal(random_scores(len(val_pts), seed=args.seed + 1), q=args.q)
    res_rnd = evaluate_groups(rnd, labels, groups, thr_rnd)

    # Tables
    table = client_table(res_model)
    comparison = compare_settings({name: res_model, "random": res_rnd})
    pooled = {name: pooled_evaluate(scores, labels, groups, thr),
              "random": pooled_evaluate(rnd, labels, groups, thr_rnd)}

    with pd.option_context("display.width", 160, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        say(f"\nPer client ({name}):\n{table}")
        say(f"\nAcross clients:\n{client_summary(table)}")
        say(f"\nMean over clients with attacks:\n{comparison}")
    say("\nPooled (all clients as one test set):")
    for n, r in pooled.items():
        say(summary_row(r, n))
    oracle = oracle_raw_f1(scores, labels)
    say(f"oracle raw F1 (threshold picked on test labels, upper bound): {oracle:.3f}")

    # Save (config.json, written by the tracker, holds the inputs)
    np.savez_compressed(out / "scores.npz", val_points=val_pts, test_points=scores,
                        labels=labels, groups=groups, random_points=rnd)
    table.to_csv(out / "per_client.csv")
    client_table(res_rnd).to_csv(out / "per_client_random.csv")
    comparison.to_csv(out / "comparison.csv")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    run.log_metrics(0, scalars(pooled[name], "test/"))
    minutes = round((time.perf_counter() - t0) / 60, 1)
    say(f"\nSaved to {out}  ({minutes} min)")
    results = final_results(pooled=pooled[name], pooled_random=pooled["random"],
                            per_client=table, threshold=thr, threshold_random=thr_rnd,
                            oracle=oracle, features=d["features"], n_parameters=n_params,
                            history=history)
    results["excluded_sensors"] = list(d["excluded"])
    results["minutes"] = minutes
    run.finish(results)


if __name__ == "__main__":
    main()
