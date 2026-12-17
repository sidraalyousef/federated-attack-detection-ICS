"""HAI 23.05 test of the frozen SWaT recipe: FedAvg (+ personalisation) or FedProx in Flower.

Same as ``experiments.conv_ae_diffc_flower`` (``run_simulation``, 20 rounds x 1 local
epoch, server-side SWA over rounds 11-20, ``--personalize-epochs``,
``--global-weights``), on the 4 HAI clients H1-H4 (``split_hai_clients``) with
the D1 channels (``conv_ae_diffc_hai.load_hai_d1``). See
``experiments/conv_ae_diffc_hai/FREEZE.md`` for what is frozen.

Differences to the SWaT script:

* The strategy is ``LoggedFedAvg`` / ``LoggedFedProx`` from
  ``experiments.conv_ae_diffc_flower_fedprox``: if any client fails in a round
  (most often a Ray worker killed for memory), the run stops instead of
  averaging the clients that are left.
* ``--strategy fedprox --mu 0.01`` is the secondary FedProx row (mu is not tuned
  on HAI). The headline FL recipe is FedAvg + ``--personalize-epochs 3``.
* Each client's threshold (``factor``) and 6 h block log (``updates``) are saved
  in the results (``stream``).

Needs Ray for training (Linux): ``pip install "flwr[simulation]"``. With
``--global-weights`` no Ray is needed.

Run from the repo root:

    python -m experiments.conv_ae_diffc_hai_flower --rounds 2 --no-register     # quick check
    python -m experiments.conv_ae_diffc_hai_flower --seed 0                     # FedAvg
    python -m experiments.conv_ae_diffc_hai_flower --seed 0 --personalize-epochs 3 \\
        --global-weights experiments/conv_ae_diffc_hai_flower/outputs/<run>/global_swa.pt
    python -m experiments.conv_ae_diffc_hai_flower --seed 0 --strategy fedprox --mu 0.01

Add ``--scaler client`` to scale every client with its own training data.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.conv_ae_diffc_flower import personalize
from experiments.conv_ae_diffc_hai import DIFF_RULE, load_hai_d1, report_hai, stream_hai_client
from src.data_loaders.client_scaler import (
    add_scaler_arg,
    apply_scaler,
    check_weights_scaler,
    scaler_tag,
)
from src.data_loaders.hai_clients import split_hai_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.federated.fedavg import client_seed
from src.models import ConvAE, get_parameters, score_windows, set_parameters, train_ae
from src.tracking import start_run

EXPERIMENT = "conv_ae_diffc_hai_flower"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw-dir", default="data/raw/hai")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--swa-start", type=int, default=None,
                   help="first round whose global weights are averaged (default rounds//2+1)")
    p.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    p.add_argument("--mu", type=float, default=None,
                   help="FedProx proximal weight (default 0.01; only with --strategy fedprox)")
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--personalize-epochs", type=int, default=0,
                   help="after training, each client trains the global model this many epochs "
                        "on its own normal train windows before streaming (0 = off)")
    p.add_argument("--global-weights", type=Path, default=None,
                   help="skip training: load this global_swa.pt from an earlier run (same seed)")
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
    if a.strategy == "fedavg":
        if a.mu not in (None, 0.0):
            p.error("--mu is for --strategy fedprox")
        a.mu = 0.0
    else:
        a.mu = 0.01 if a.mu is None else a.mu
        if a.mu < 0:
            p.error("--mu must be >= 0")
    return a


def run_name(strategy: str, mu: float, personalize: int = 0) -> str:
    strat = "FedAvg" if strategy == "fedavg" else f"FedProx mu{mu:g}"
    return (f"HAI Flower {strat} diffc_psb SWA {DIFF_RULE} time-4"
            + (f" pers{personalize}" if personalize else ""))


def train_flower_hai(clients, args, run) -> list[np.ndarray]:
    """``conv_ae_diffc_flower.train_flower`` (same closure over the clients' arrays)
    with ``LoggedFedAvg`` / ``LoggedFedProx``. Returns the SWA weights."""
    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.simulation import run_simulation

    from experiments.conv_ae_diffc_flower_fedprox import LoggedFedAvg, LoggedFedProx

    data = [{k: c[k] for k in ("name", "train", "val")} for c in clients]
    names = [c["name"] for c in data]
    n_features = data[0]["train"].shape[1]
    threads = args.cpus_per_client

    def client_model(msg, context):
        torch.set_num_threads(threads)
        pid = int(context.node_config["partition-id"])
        model = ConvAE(n_features=n_features, window=WINDOW)
        set_parameters(model, msg.content["arrays"].to_numpy_ndarrays())
        return pid, data[pid], model

    client_app = ClientApp()

    @client_app.train()
    def train(msg, context):
        pid, c, model = client_model(msg, context)
        cfg = msg.content["config"]
        w = make_windows(c["train"], WINDOW, TRAIN_STRIDE)
        hist = train_ae(model, w, epochs=int(cfg["local_epochs"]),
                        seed=client_seed(int(cfg["seed"]), int(cfg["server-round"])),
                        device="cpu", verbose=False,
                        prox_mu=float(cfg.get("proximal-mu", 0.0)))  # sent by FedProx
        content = RecordDict({
            "arrays": ArrayRecord.from_numpy_ndarrays(get_parameters(model)),
            "metrics": MetricRecord({"train_loss": float(hist[-1]["train_loss"]),
                                     "prox_term": float(hist[-1].get("prox_term", 0.0)),
                                     "partition-id": pid, "num-examples": len(w)})})
        return Message(content, reply_to=msg)

    @client_app.evaluate()
    def evaluate(msg, context):
        pid, c, model = client_model(msg, context)
        w = make_windows(c["val"], WINDOW, EVAL_STRIDE)[::10]
        loss = float(score_windows(model, w, device="cpu").mean())
        content = RecordDict({"metrics": MetricRecord({"eval_loss": loss, "partition-id": pid,
                                                       "num-examples": len(w)})})
        return Message(content, reply_to=msg)

    swa = {"sum": None, "n": 0}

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
        kw = {"min_train_nodes": n, "min_evaluate_nodes": n, "min_available_nodes": n,
              "run": run, "names": names}
        strategy = (LoggedFedProx(proximal_mu=args.mu, **kw) if args.strategy == "fedprox"
                    else LoggedFedAvg(**kw))
        strategy.start(grid=grid, initial_arrays=start, num_rounds=args.rounds,
                       train_config=ConfigRecord({"local_epochs": args.local_epochs,
                                                  "seed": args.seed}),
                       evaluate_fn=collect)

    run_simulation(server_app=server, client_app=client_app, num_supernodes=len(data),
                   backend_config={"client_resources": {"num_cpus": args.cpus_per_client}})

    if swa["n"] != args.rounds - args.swa_start + 1:
        raise RuntimeError(f"SWA got {swa['n']} rounds, expected "
                           f"{args.rounds - args.swa_start + 1}: did the simulation finish?")
    return [(s / swa["n"]).astype(np.float32) for s in swa["sum"]]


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
    name = run_name(args.strategy, args.mu, args.personalize_epochs) + scaler_tag(args.scaler)
    if args.global_weights:
        check_weights_scaler(args.global_weights, args.scaler)
    config = {"name": name, "dataset": "HAI 23.05", "model": "ConvAE", "split": "time",
              "n_clients": len(clients), "client_names": [c["name"] for c in clients],
              "client_rows": {c["name"]: {k: len(c[k]) for k in ("train", "val", "attack")}
                              for c in clients},
              "n_sensors": int(d["train"].shape[1]), "diff_rule": DIFF_RULE,
              "dropped_constant": d["dropped_constant"],
              "rounds": args.rounds, "local_epochs": args.local_epochs,
              "swa_start": args.swa_start, "swa": "server, over global weights",
              "finetune": not args.no_finetune, "alarm_rule": "psb, fitted per client",
              "strategy": "FedAvg" if args.strategy == "fedavg" else "FedProx", "mu": args.mu,
              "runner": "flower-simulation (ray)",
              "personalize_epochs": args.personalize_epochs,
              "global_weights": str(args.global_weights) if args.global_weights else None,
              "cpus_per_client": args.cpus_per_client, "scaler": args.scaler, "seed": args.seed,
              "threads": torch.get_num_threads(),
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
              "device": args.device, "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        model = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
        if args.global_weights:
            model.load_state_dict(torch.load(args.global_weights, map_location="cpu"))
            run.logger.info(f"training skipped: global weights from {args.global_weights}")
        else:
            set_parameters(model, train_flower_hai(clients, args, run))
        torch.save(model.state_dict(), run.dir / "global_swa.pt")
        ratios, client_val, info = [], {}, {}
        for c in clients:
            state, client_val[c["name"]] = personalize(model, c, args, run)
            r, info[c["name"]] = stream_hai_client(state, c, args, run)
            ratios.append(r)
        run.finish({"client_val_loss": client_val, "stream": info,
                    **report_hai(clients, ratios, args.rounds, run)})


if __name__ == "__main__":
    main()
