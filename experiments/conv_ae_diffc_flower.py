"""diffc_psb + SWA trained with FedAvg in the real Flower simulation (Ray backend).

Same recipe as ``experiments.conv_ae_diffc_fedavg`` (by-time clients, 20 rounds x 1
local epoch, server-side SWA over the later rounds, alarm rule and online
fine-tuning fitted per client), but the training rounds run through Flower's
``run_simulation``: every client is a ``ClientApp`` on its own virtual node, and
the server is a ``ServerApp`` running Flower's ``FedAvg`` strategy. Weights travel
as Flower messages; nothing but weights and the number of windows leaves a client.

Needs Ray, which has no Windows build for Python 3.14: run on Linux / WSL2 with
``pip install "flwr[simulation]"``.

* SWA: the strategy's ``evaluate_fn`` gets the global weights after every round;
  the weights of rounds ``--swa-start`` .. ``--rounds`` are averaged on the server.
* Validation loss per round comes from the clients (Flower's evaluate step,
  weighted by validation windows), logged as ``fed/val_loss``.
* After training, each client streams its own attack data from the SWA weights
  (``stream_client`` of the in-process script), so the metrics are directly
  comparable with ``conv_ae_diffc_fedavg`` and ``conv_ae_diffc_local``.

Run from the repo root:

    python -m experiments.conv_ae_diffc_flower --rounds 2 --no-register   # quick check
    python -m experiments.conv_ae_diffc_flower --seed 0                   # full run

``--personalize-epochs N``: after FedAvg, each client trains the global (SWA) model
for N more epochs on its own normal training windows before streaming (personalised
FedAvg). Only the client's own normal data is used; the run logs each client's
validation loss of the global and the personalised model.

``--global-weights PATH``: skip FedAvg and start from a finished run's
``global_swa.pt`` (same seed), so several ``--personalize-epochs`` values can be
compared on one FedAvg model without training it again. No Ray needed then.

    python -m experiments.conv_ae_diffc_flower --seed 0 --personalize-epochs 1 \
        --global-weights experiments/conv_ae_diffc_flower/outputs/<run>/global_swa.pt

``--cpus-per-client`` sets how many CPUs Ray gives each client, so how many
clients train at the same time (lower RAM use with a higher value).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_diffc_fedavg import load_data, stream_client
from experiments.conv_ae_diffc_local import report
from src.data_loaders.client_scaler import (
    add_scaler_arg,
    apply_scaler,
    check_weights_scaler,
    scaler_tag,
)
from src.data_loaders.clients import split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.federated.fedavg import client_seed
from src.models import ConvAE, get_parameters, score_windows, set_parameters, train_ae
from src.tracking import start_run

EXPERIMENT = "conv_ae_diffc_flower"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--clients", type=int, default=5, choices=(3, 5))
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--swa-start", type=int, default=None,
                   help="first round whose global weights are averaged (default rounds//2+1)")
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--personalize-epochs", type=int, default=0,
                   help="after FedAvg, each client trains the global model this many epochs "
                        "on its own normal train windows before streaming (0 = off)")
    p.add_argument("--global-weights", type=Path, default=None,
                   help="skip FedAvg: load this global_swa.pt from an earlier run (same seed)")
    p.add_argument("--diff-rule", default="S2", choices=["S2", "D1", "D2"])
    p.add_argument("--cpus-per-client", type=int, default=2,
                   help="CPUs Ray reserves for each client (and torch threads per client)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=3,
                   help="torch CPU threads for personalisation and streaming (0 = torch default)")
    p.add_argument("--device", default="cpu", help="device for the per-client streaming step")
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    add_scaler_arg(p)
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    a = p.parse_args()
    if a.personalize_epochs < 0:
        p.error("--personalize-epochs must be 0 or more")
    if a.rounds < 1 or a.local_epochs < 1:
        p.error("--rounds and --local-epochs must be at least 1")
    if a.swa_start is None:
        a.swa_start = a.rounds // 2 + 1
    if not 1 <= a.swa_start <= a.rounds:
        p.error("--swa-start must be between 1 and --rounds")
    return a


def run_name(n_clients: int, rule: str = "S2", personalize: int = 0) -> str:
    return (f"Flower FedAvg diffc_psb SWA {'' if rule == 'S2' else rule + ' '}time-{n_clients}"
            + (f" pers{personalize}" if personalize else ""))


def train_flower(clients, args, run) -> tuple[list[np.ndarray], list[dict]]:
    """FedAvg through Flower's simulation engine. Returns (SWA weights, per-round history)."""
    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    data = [{k: c[k] for k in ("name", "train", "val")} for c in clients]
    n_features = data[0]["train"].shape[1]
    threads = args.cpus_per_client

    def client_model(msg, context):
        torch.set_num_threads(threads)
        c = data[int(context.node_config["partition-id"])]
        model = ConvAE(n_features=n_features, window=WINDOW)
        set_parameters(model, msg.content["arrays"].to_numpy_ndarrays())
        return c, model

    client_app = ClientApp()

    @client_app.train()
    def train(msg, context):
        c, model = client_model(msg, context)
        cfg = msg.content["config"]
        w = make_windows(c["train"], WINDOW, TRAIN_STRIDE)
        hist = train_ae(model, w, epochs=int(cfg["local_epochs"]),
                        seed=client_seed(int(cfg["seed"]), int(cfg["server-round"])),
                        device="cpu", verbose=False)
        content = RecordDict({
            "arrays": ArrayRecord.from_numpy_ndarrays(get_parameters(model)),
            "metrics": MetricRecord({"train_loss": float(hist[-1]["train_loss"]),
                                     "num-examples": len(w)})})
        return Message(content, reply_to=msg)

    @client_app.evaluate()
    def evaluate(msg, context):
        c, model = client_model(msg, context)
        w = make_windows(c["val"], WINDOW, EVAL_STRIDE)[::10]
        loss = float(score_windows(model, w, device="cpu").mean())
        content = RecordDict({"metrics": MetricRecord({"eval_loss": loss,
                                                       "num-examples": len(w)})})
        return Message(content, reply_to=msg)

    swa = {"sum": None, "n": 0}
    captured = {}

    def collect(server_round, arrays):
        """Called by the strategy with the global weights after each round (and round 0)."""
        if server_round >= args.swa_start:
            p = [a.astype(np.float64) for a in arrays.to_numpy_ndarrays()]
            swa["sum"] = p if swa["sum"] is None else [s + x for s, x in zip(swa["sum"], p)]
            swa["n"] += 1
        return None

    server = ServerApp()

    @server.main()
    def main(grid, context):
        torch.manual_seed(args.seed)
        start = ArrayRecord.from_numpy_ndarrays(
            get_parameters(ConvAE(n_features=n_features, window=WINDOW)))
        n = len(data)
        result = FedAvg(min_train_nodes=n, min_evaluate_nodes=n, min_available_nodes=n).start(
            grid=grid, initial_arrays=start, num_rounds=args.rounds,
            train_config=ConfigRecord({"local_epochs": args.local_epochs, "seed": args.seed}),
            evaluate_fn=collect)
        captured["train"] = result.train_metrics_clientapp
        captured["evaluate"] = result.evaluate_metrics_clientapp

    run_simulation(server_app=server, client_app=client_app, num_supernodes=len(data),
                   backend_config={"client_resources": {"num_cpus": args.cpus_per_client}})

    if swa["n"] != args.rounds - args.swa_start + 1:
        raise RuntimeError(f"SWA got {swa['n']} rounds, expected "
                           f"{args.rounds - args.swa_start + 1}: did the simulation finish?")
    history = []
    for rnd in range(1, args.rounds + 1):
        row = {"round": rnd}
        for key, src in (("train_loss", "train"), ("eval_loss", "evaluate")):
            m = captured.get(src, {}).get(rnd)
            if m is not None and key in dict(m):
                row[key] = float(dict(m)[key])
        history.append(row)
        run.log_metrics(rnd, {f"fed/{k.replace('eval_loss', 'val_loss')}": v
                              for k, v in row.items() if k != "round"})
        run.logger.info(f"round {rnd}/{args.rounds}  " + "  ".join(
            f"{k} {v:.6f}" for k, v in row.items() if k != "round"))
    final = [(s / swa["n"]).astype(np.float32) for s in swa["sum"]]
    return final, history


def personalize(global_model, client, args, run):
    """Client's starting weights for streaming, and its validation loss before/after.

    With ``--personalize-epochs 0`` this is the global model unchanged. Otherwise the
    client trains a copy of it on its own normal train windows (normal data only, no
    attack labels), so it can fit its own part of the plant's drift. The validation
    losses are on the client's own normal validation data.
    """
    model = ConvAE(n_features=client["train"].shape[1], window=WINDOW)
    model.load_state_dict(global_model.state_dict())
    val_w = make_windows(client["val"], WINDOW, EVAL_STRIDE)[::10]
    out = {"global": float(score_windows(model, val_w, device=args.device).mean())}
    if args.personalize_epochs > 0:
        train_ae(model, make_windows(client["train"], WINDOW, TRAIN_STRIDE),
                 epochs=args.personalize_epochs, seed=client_seed(args.seed, 0),
                 device=args.device, verbose=False)
        out["personalized"] = float(score_windows(model, val_w, device=args.device).mean())
    run.log_metrics(args.rounds, {f"val_loss/{k}/{client['name']}": v for k, v in out.items()})
    run.logger.info(f"{client['name']}  val loss " + "  ".join(f"{k} {v:.6f}" for k, v in out.items()))
    return model.state_dict(), out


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
    clients = split_clients(d, n_clients=args.clients)
    clients = apply_scaler(clients, d, args.scaler)
    name = (run_name(args.clients, args.diff_rule, args.personalize_epochs)
            + scaler_tag(args.scaler))
    if args.global_weights:
        check_weights_scaler(args.global_weights, args.scaler)
    config = {"name": name, "model": "ConvAE", "split": "time", "n_clients": args.clients,
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "rounds": args.rounds, "local_epochs": args.local_epochs,
              "swa_start": args.swa_start, "swa": "server, over global weights",
              "finetune": not args.no_finetune, "alarm_rule": "psb, fitted per client",
              "strategy": "FedAvg", "runner": "flower-simulation (ray)",
              "personalize_epochs": args.personalize_epochs,
              "global_weights": str(args.global_weights) if args.global_weights else None,
              "cpus_per_client": args.cpus_per_client, "scaler": args.scaler, "seed": args.seed,
              "threads": torch.get_num_threads(),
              "device": args.device, "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        model = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
        if args.global_weights:
            model.load_state_dict(torch.load(args.global_weights, map_location="cpu"))
            history = None
            run.logger.info(f"FedAvg skipped: global weights from {args.global_weights}")
        else:
            final, history = train_flower(clients, args, run)
            set_parameters(model, final)
        torch.save(model.state_dict(), run.dir / "global_swa.pt")
        ratios, client_val = [], {}
        for c in clients:
            state, client_val[c["name"]] = personalize(model, c, args, run)
            ratios.append(stream_client(state, c, args, run))
        run.finish({"history": history, "client_val_loss": client_val,
                    **report(clients, ratios, args.clients, args.rounds, run)})


if __name__ == "__main__":
    main()
