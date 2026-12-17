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

``--split stage``: the stage-split baseline for the stage runs of
``experiments.conv_ae_diffc_flower_fedprox``. Clients are the plant stages S1, S2, S3+6,
S4, S5 (``split_clients_by_stage``): each trains a ConvAE on only its own channels
over the whole training period, nothing is shared (the same network as
``StageConvAE``, whose local/shared split doesn't matter when nothing is averaged).
Every stage streams the whole attack file and the plant raises an alarm when any
stage is above its own threshold, scored on the same C1 / C2-C5 periods as the time
split (same scoring as ``report_stage`` in the Flower stage script).

``--sidak`` (stage split): each stage's threshold is set at the validation
percentile 100 * 0.99 ** (1 / n_stages) (99.8 for 5 stages) instead of 99, so that 5
independent stages together raise about 1% false alarms on normal data (Sidak
correction), the same target as the single p99 threshold of the time split. The
stages are not independent, so the real plant rate on validation is at most 1%.

``--small-models`` (stage split): each stage's latent size is scaled to its number of
channels, ``max(2, round(16 * channels / 55))``, so a stage model compresses its input
about as much as the centralized model (~14x). With the default latent of 16 a stage
model compresses only 2-4x and can almost copy its input.

``--centralized`` (time split): the centralized diffc_psb + SWA model (one model on
all training windows, trained exactly as in ``experiments.conv_ae_winners``), streamed
exactly like the FedAvg clients: each client starts again from the trained weights,
with its own validation slice (rolling-median start, bars, threshold) and its own
training windows for replay. So the only difference from FedAvg (``--personalize-epochs
0``) is how the starting weights were trained. (Runs named "Centralized cold-start"
in the registry used the full 19.7 h validation set per client instead, which delays
the rolling median by about 12 h: not comparable with FedAvg.)

``--threads`` (default 3, as ``conv_ae_winners``) fixes torch's CPU threads, so
repeated runs give the same numbers on one machine.

Run from the repo root:

    python -m experiments.conv_ae_diffc_local --epochs 2 --no-register   # quick check
    python -m experiments.conv_ae_diffc_local --split stage --seed 0     # stage split
    python -m experiments.conv_ae_diffc_local --seed 0                   # full run
    python -m experiments.conv_ae_diffc_local --seed 0 --diff-rule D1    # name-free channels
    python -m experiments.conv_ae_diffc_local --split stage --sidak --seed 0
    python -m experiments.conv_ae_diffc_local --centralized --seed 0
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_diffc_fedavg import load_data, stream_client
from experiments.conv_ae_winners import SPLITS, metrics
from src.data_loaders.client_scaler import add_scaler_arg, apply_scaler, scaler_tag
from src.data_loaders.clients import (
    attack_bounds,
    merged_stages_tag,
    points_from_clients,
    split_clients,
    split_clients_by_stage,
)
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    TRAIN_STRIDE,
    WINDOW,
    make_windows,
)
from src.eval import evaluate
from src.eval.federated import pooled_evaluate
from src.eval.vertical import evaluate_any_alarm, evaluate_stages, points_from_stages
from src.federated.fedavg import client_seed
from src.models import ConvAE, score_windows, train_ae
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_local"
LATENT = 16  # ConvAE's default latent size


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--split", choices=["time", "stage"], default="time",
                   help="time: clients C1-C5 by time; "
                        "stage: clients S1, S2, S3+6, S4, S5 by plant stage")
    p.add_argument("--clients", type=int, default=5, choices=(3, 5),
                   help="time split only")
    p.add_argument("--epochs", type=int, default=20,
                   help="epochs per client (20 = FedAvg's 20 rounds x 1 local epoch)")
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--centralized", action="store_true",
                   help="time split: one centralized model, each client's period streamed "
                        "from a fresh start (comparable with FedAvg / local-only)")
    p.add_argument("--sidak", action="store_true",
                   help="stage split: per-stage threshold percentile 100*0.99**(1/n_stages)")
    p.add_argument("--small-models", action="store_true",
                   help="stage split: latent size scaled to each stage's number of channels")
    p.add_argument("--diff-rule", default="S2", choices=["S2", "D1", "D2"],
                   help="difference channels, as in conv_ae_diffc_fedavg")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=3, help="torch CPU threads (0 = torch default)")
    p.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    add_scaler_arg(p)
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    a = p.parse_args()
    if a.epochs < 2:
        p.error("--epochs must be at least 2 (SWA needs a second half)")
    if a.centralized and a.split != "time":
        p.error("--centralized is for the time split")
    if a.centralized and a.scaler == "client":
        p.error("--scaler client is not for --centralized (one model on pooled data)")
    if a.sidak and a.split != "stage":
        p.error("--sidak is for the stage split")
    if a.small_models and a.split != "stage":
        p.error("--small-models is for the stage split")
    return a


def run_name(n_clients: int, rule: str = "S2", split: str = "time",
             centralized: bool = False, sidak: bool = False, merged: str = "",
             small: bool = False) -> str:
    """``merged``: ``merged_stages_tag(clients)``, e.g. ``... SWA stage-5-S3+6 sidak``."""
    who = "Centralized client-val" if centralized else "Local-only"
    return (f"{who} diffc_psb SWA {'' if rule == 'S2' else rule + ' '}"
            f"{split}-{n_clients}{merged}"
            + (" small" if small else "") + (" sidak" if sidak else ""))


def stage_latent(n_channels: int, n_total: int) -> int:
    """Latent size giving a stage about the centralized model's compression (at least 2)."""
    return max(2, round(LATENT * n_channels / n_total))


def train_local(client, args, run) -> ConvAE:
    """One client's own model: trained on its normal train windows only."""
    torch.manual_seed(args.seed)  # same starting weights for every client, as in FedAvg
    n_features = client["train"].shape[1]
    latent = getattr(args, "latents", {}).get(client["name"], LATENT)
    model = ConvAE(n_features=n_features, window=WINDOW, latent=latent)
    train_w = make_windows(client["train"], WINDOW, TRAIN_STRIDE)
    val_w = make_windows(client["val"], WINDOW, EVAL_STRIDE)
    history = train_ae(model, train_w, epochs=args.epochs, weight_avg="swa",
                       seed=client_seed(args.seed, 0), device=args.device, verbose=False)
    val = float(score_windows(model, val_w[::10], device=args.device).mean())
    run.log_metrics(args.epochs, {f"local/train_loss/{client['name']}": history[-1]["train_loss"],
                                  f"local/val_loss/{client['name']}": val})
    run.logger.info(f"{client['name']}  train {history[-1]['train_loss']:.6f}  val {val:.6f}")
    return model


def train_central(d, args, run) -> ConvAE:
    """The centralized model, trained as ``get_model`` in ``experiments.conv_ae_winners``."""
    torch.manual_seed(args.seed)
    model = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
    history = train_ae(model, make_windows(d["train"], WINDOW, TRAIN_STRIDE), epochs=args.epochs,
                       weight_avg="swa", seed=args.seed, device=args.device, verbose=False)
    val = float(score_windows(model, make_windows(d["val"], WINDOW, EVAL_STRIDE)[::10],
                              device=args.device).mean())
    run.log_metrics(args.epochs, {"central/train_loss": history[-1]["train_loss"],
                                  "central/val_loss": val})
    run.logger.info(f"centralized  train {history[-1]['train_loss']:.6f}  val {val:.6f}")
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


def report_stage(ratios, clients, d, step: int, run) -> dict:
    """Stage split: plant alarm = any stage above its own threshold.

    Same scoring as ``report_stage`` in ``experiments.conv_ae_diffc_flower_fedprox``
    (copied here so this script doesn't need Flower's simulation extra): the
    plant score on the C1 / C2-C5 / whole-file periods of the 5-client time
    split, plus each stage on its own. Saves ``scores.npz``, returns the results.
    """
    labels = np.asarray(clients[0]["attack_labels"])
    stage_pts = points_from_stages(ratios, clients)              # {stage: score / threshold}
    plant = np.max(np.vstack(list(stage_pts.values())), axis=0)  # NaN where any stage is NaN
    groups = np.empty(len(labels), dtype=object)
    for k, (a, b) in enumerate(attack_bounds(d["attack_timestamps"], 5), start=1):
        groups[a:b] = f"C{k}"
    groups = groups.astype(str)
    np.savez_compressed(run.dir / "scores.npz", plant=plant.astype(np.float32),
                        labels=labels, periods=groups,
                        **{f"stage_{k}": v.astype(np.float32) for k, v in stage_pts.items()})

    per_stage = {}
    for name, res in evaluate_stages(stage_pts, labels, 1.0).items():
        m = {k: res[k] for k in ("raw_precision", "raw_recall", "raw_f1", "fpr",
                                 "n_segments_detected", "n_false_alarms") if k in res}
        per_stage[name] = m
        run.log_metrics(step, scalars(m, f"test/{name}/"))
        run.logger.info(f"{name} alone, whole file: recall {m['raw_recall']:.3f}  false alarms "
                        f"{m['fpr']:.2%}  attacks {m['n_segments_detected']}")

    by_split = {k: metrics(plant, labels, groups, v) for k, v in SPLITS.items()}
    for k, m in by_split.items():
        run.log_metrics(step, scalars(m, f"test/{k.split(' ')[0]}/"))
        run.logger.info(f"plant, {k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    test = np.isin(groups, SPLITS["C2-C5 (test)"])            # the same stages on C2-C5 only
    per_stage_test = {}
    for name, res in evaluate_stages({k: v[test] for k, v in stage_pts.items()},
                                     labels[test], 1.0).items():
        m = {k: res[k] for k in ("raw_precision", "raw_recall", "raw_f1", "fpr",
                                 "n_segments_detected", "n_false_alarms") if k in res}
        per_stage_test[name] = m
        run.log_metrics(step, scalars(m, f"test/C2-C5/{name}/"))
        run.logger.info(f"{name} alone, C2-C5: recall {m['raw_recall']:.3f}  false alarms "
                        f"{m['fpr']:.2%}  attacks {m['n_segments_detected']}")
    plant_res = evaluate_any_alarm(stage_pts, labels, 1.0)
    run.logger.info("alarms per stage (false alarms): " + ", ".join(
        f"{k} {plant_res['stage_alarms'][k]} ({plant_res['stage_false_alarms'][k]})"
        for k in stage_pts))
    return {"pooled": plant_res, "splits": by_split, "per_stage": per_stage,
            "per_stage_C2-C5": per_stage_test}


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
        omp = os.environ.get("OMP_NUM_THREADS")
        if omp != str(args.threads):
            print(f"WARNING: OMP_NUM_THREADS={omp}, --threads {args.threads}: set both to the "
                  "same value for reproducible numbers", flush=True)
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    if args.split == "stage":
        clients = split_clients_by_stage(d)
    else:
        clients = split_clients(d, n_clients=args.clients)
    clients = apply_scaler(clients, d, args.scaler)
    args.q = 100 * 0.99 ** (1 / len(clients)) if args.sidak else 99.0
    n_total = int(d["train"].shape[1])
    args.latents = {c["name"]: stage_latent(c["train"].shape[1], n_total) if args.small_models
                    else LATENT for c in clients}
    name = run_name(len(clients), args.diff_rule, args.split, args.centralized, args.sidak,
                    merged_stages_tag(clients), args.small_models) + scaler_tag(args.scaler)
    config = {"name": name, "model": "ConvAE", "split": args.split, "n_clients": len(clients),
              "client_names": [c["name"] for c in clients],
              "client_channels": {c["name"]: int(c["train"].shape[1]) for c in clients},
              "client_latent": args.latents, "n_sensors": n_total, "diff_rule": args.diff_rule,
              "epochs": args.epochs,
              "swa": "second half of the epochs" + ("" if args.centralized else ", per client"),
              "finetune": not args.no_finetune,
              "alarm_rule": "psb, fitted per client on its own validation data",
              "threshold_percentile": args.q,
              "strategy": "centralized, streamed per client like FedAvg" if args.centralized
              else "local-only", "scaler": args.scaler, "seed": args.seed, "device": args.device,
              "threads": torch.get_num_threads(), "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        ratios = []
        if args.centralized:
            state = train_central(d, args, run).state_dict()
            for c in clients:  # each client's own val / train, as in FedAvg
                ratios.append(stream_client(state, c, args, run))
        else:
            for c in clients:
                model = train_local(c, args, run)
                ratios.append(stream_client(model.state_dict(), c, args, run))
        if args.split == "stage":
            run.finish(report_stage(ratios, clients, d, args.epochs, run))
        else:
            run.finish(report(clients, ratios, args.clients, args.epochs, run))


if __name__ == "__main__":
    main()
