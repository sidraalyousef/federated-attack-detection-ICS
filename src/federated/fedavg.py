"""Federated averaging (FedAvg) with the placeholder autoencoder, run in-process.

Two runners share the same Flower ``NumPyClient`` (``AEClient``):

* ``run_fedavg``: a plain in-process loop with Flower's own weighted average
  (``aggregate``). Works anywhere flwr and torch are installed. Used because
  Flower's simulation engine needs Ray, which has no build for Python 3.14 on
  Windows.
* ``run_flower_simulation``: the real Flower simulation (``run_simulation``,
  ``FedAvg`` strategy). Needs ``pip install "flwr[simulation]"``; run it on
  Linux / WSL2, where Ray is supported.

Only normal training windows are used for training; the attack windows are
never touched here. ``make_model`` is the one place to change when the real
model is chosen. The model is still the placeholder (``LinearAE`` for the time
split, ``StageAE`` for the stage split); runs are named after it.

Seeding: ``torch.manual_seed(seed)`` is called before the clients and the
starting model are built, and client training in round ``r`` uses seed
``seed * 10000 + r`` (so ``--seed 0`` keeps the per-round seeds used before).

    python -m src.federated.fedavg --split time --clients 5 --rounds 5
    python -m src.federated.fedavg --split time --clients 5 --rounds 2 --no-register
    python -m src.federated.fedavg --split time --clients 5 --rounds 5 --simulation

Each command-line run gets its own folder ``experiments/fedavg/outputs/<run_id>/``
(``--out`` sets the base folder) with config.json, metrics.csv
(``fed/val_loss`` and ``fed/val_loss/<client>`` per round), results.json,
run.log, ``tb/`` and the final global parameters, plus a registry file
(``--no-register`` skips it). See ``src/tracking.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.server.strategy.aggregate import aggregate

from src.data_loaders.clients import split_clients, split_clients_by_stage
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, make_windows, prepare_swat
from src.models import (LinearAE, StageAE, get_parameters, local_keys,
                        score_windows, set_parameters, shared_keys, train_ae)

WINDOW = 60
OUT_DIR = Path("experiments/fedavg/outputs")


def client_seed(seed: int, server_round: int) -> int:
    """Training seed of every client in ``server_round`` (seed 0 -> the round number)."""
    return seed * 10000 + server_round


def model_name(split: str) -> str:
    """Class name of the placeholder model ``make_model`` builds for ``split``."""
    return "StageAE" if split == "stage" else "LinearAE"


def make_model(n_features: int, split: str = "time"):
    """Placeholder model. Swap the body when the final architecture is decided."""
    if split == "stage":
        return StageAE(n_features, window=WINDOW)
    return LinearAE(n_features=n_features, window=WINDOW, latent=32)


class AEClient(NumPyClient):
    """One federated client. Uses its normal train windows and val windows only."""

    def __init__(self, client, split: str = "time"):
        self.name = client["name"]
        # Only normal data is cut into windows; the attack data is never touched.
        self.train = make_windows(client["train"], WINDOW, TRAIN_STRIDE)
        self.val = make_windows(client["val"], WINDOW, EVAL_STRIDE)
        self.model = make_model(self.train.shape[2], split)
        self.keys = shared_keys(self.model)

    def get_parameters(self, config):
        return get_parameters(self.model, self.keys)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters, self.keys)
        rnd = config.get("server-round", config.get("server_round", 0))
        train_ae(self.model, self.train, epochs=config.get("local_epochs", 1),
                 seed=client_seed(config.get("seed", 0), rnd), device="cpu", verbose=False)
        return get_parameters(self.model, self.keys), len(self.train), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters, self.keys)
        s = score_windows(self.model, self.val, device="cpu")
        return float(s.mean()), len(self.val), {}


def run_fedavg(clients, split: str = "time", rounds: int = 5, local_epochs: int = 1,
               verbose: bool = True, seed: int = 0, run=None):
    """FedAvg over ``clients`` (output of ``split_clients`` / ``split_clients_by_stage``).

    ``seed`` seeds the starting weights and each round's client training.
    ``run`` (optional ``src.tracking.Run``) gets ``fed/val_loss`` and
    ``fed/val_loss/<client>`` every round, and the round lines in its log.

    Returns ``(global_params, history, workers)``. ``global_params`` is the final
    averaged list of arrays. ``history`` has one dict per round: ``round`` and
    ``val_loss`` (mean validation reconstruction error over clients, weighted by
    val windows). ``workers`` are the ``AEClient`` objects with the final global
    weights loaded, each model also holding the client's own local layers (stage
    split), ready to score val and attack windows.
    """
    torch.manual_seed(seed)
    workers = [AEClient(c, split) for c in clients]
    # Every client starts from the same weights.
    global_params = workers[0].get_parameters({})
    history = []
    for rnd in range(1, rounds + 1):
        cfg = {"local_epochs": local_epochs, "server-round": rnd, "seed": seed}
        results = []
        for wk in workers:
            params, n, _ = wk.fit(global_params, cfg)
            results.append((params, n))
        global_params = aggregate(results)
        losses = [wk.evaluate(global_params, cfg)[:2] for wk in workers]
        val_loss = sum(l * n for l, n in losses) / sum(n for _, n in losses)
        history.append({"round": rnd, "val_loss": val_loss})
        if run is not None:
            run.log_metrics(rnd, {"fed/val_loss": val_loss,
                                  **{f"fed/val_loss/{wk.name}": float(lo)
                                     for wk, (lo, _) in zip(workers, losses)}})
        line = f"round {rnd}/{rounds}  val_loss {val_loss:.6f}"
        if run is not None:
            run.logger.info(line)
        elif verbose:
            print(line, flush=True)
    for wk in workers:
        set_parameters(wk.model, global_params, wk.keys)
    return global_params, history, workers


def run_flower_simulation(clients, split: str = "time", rounds: int = 5,
                          local_epochs: int = 1, out: str = "global_params.npz",
                          seed: int = 0, run=None):
    """Real Flower simulation (Ray backend). Saves the final global arrays to
    ``out`` (to ``run.dir / "global_params.npz"`` when ``run`` is given).

    Simulated clients are recreated every round, so a stage client's own layers
    are kept in ``context.state`` between rounds (empty for the time split).

    Seeding: the starting model is built after ``torch.manual_seed(seed)``; a
    client's first-round local layers after ``torch.manual_seed(client_seed(seed,
    partition))``; training uses the same per-round seeds as :func:`run_fedavg`.

    With ``run``, the per-round aggregated validation loss
    (``result.evaluate_metrics_clientapp``) is logged as ``fed/val_loss`` after
    the simulation. Per-client losses are not in the aggregated result, so they
    are not logged. Returns that per-round history (list of dicts).
    """
    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    data = [{k: c[k] for k in ("name", "train", "val")} for c in clients]

    class _SimClient(AEClient):
        def __init__(self, client, split, context):
            super().__init__(client, split)
            self.context = context
            saved = context.state.get("local")
            if saved is not None:
                set_parameters(self.model, saved.to_numpy_ndarrays(), local_keys(self.model))

        def fit(self, parameters, config):
            res = super().fit(parameters, config)
            lk = local_keys(self.model)
            if lk:
                self.context.state["local"] = ArrayRecord.from_numpy_ndarrays(
                    get_parameters(self.model, lk))
            return res

    def make_client(context):
        pid = int(context.node_config["partition-id"])
        torch.manual_seed(client_seed(seed, pid))
        return _SimClient(data[pid], split, context)

    client_app = ClientApp()

    @client_app.train()
    def train(msg, context):
        params, n, _ = make_client(context).fit(
            msg.content["arrays"].to_numpy_ndarrays(), dict(msg.content["config"]))
        content = RecordDict({"arrays": ArrayRecord.from_numpy_ndarrays(params),
                              "metrics": MetricRecord({"num-examples": n})})
        return Message(content, reply_to=msg)

    @client_app.evaluate()
    def evaluate(msg, context):
        loss, n, _ = make_client(context).evaluate(
            msg.content["arrays"].to_numpy_ndarrays(), dict(msg.content["config"]))
        content = RecordDict({"metrics": MetricRecord({"eval_loss": loss, "num-examples": n})})
        return Message(content, reply_to=msg)

    server = ServerApp()
    if run is not None:
        out = run.dir / "global_params.npz"
    captured = {}

    @server.main()
    def main(grid, context):
        torch.manual_seed(seed)
        m = make_model(data[0]["train"].shape[1], split)
        start = ArrayRecord.from_numpy_ndarrays(get_parameters(m, shared_keys(m)))
        result = FedAvg().start(grid=grid, initial_arrays=start, num_rounds=rounds,
                                train_config=ConfigRecord({"local_epochs": local_epochs,
                                                           "seed": seed}))
        print(result.evaluate_metrics_clientapp, flush=True)
        np.savez(out, *result.arrays.to_numpy_ndarrays())
        captured["evaluate"] = result.evaluate_metrics_clientapp

    run_simulation(server_app=server, client_app=client_app,
                   num_supernodes=len(data))

    history = []
    for rnd, metrics in sorted(captured.get("evaluate", {}).items()):
        loss = dict(metrics).get("eval_loss")
        if loss is None:
            continue
        history.append({"round": int(rnd), "val_loss": float(loss)})
        if run is not None:
            run.log_metrics(int(rnd), {"fed/val_loss": float(loss)})
    return history


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["time", "stage"], default="time")
    ap.add_argument("--clients", type=int, default=5, help="time split only: 5 or 3")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/raw/swat")
    ap.add_argument("--simulation", action="store_true", help="real Flower simulation (needs Ray)")
    ap.add_argument("--out", type=Path, default=OUT_DIR,
                    help="base folder; each run gets its own subfolder")
    ap.add_argument("--no-register", action="store_true",
                    help="do not write a registry file (quick checks)")
    a = ap.parse_args()
    d = prepare_swat(a.data)
    cl = split_clients_by_stage(d) if a.split == "stage" else split_clients(d, a.clients)
    runner = "flower-simulation" if a.simulation else "in-process"
    model = model_name(a.split)
    split_label = "stage" if a.split == "stage" else f"time-{len(cl)}"
    name = f"FedAvg {model} {split_label}" + (" sim" if a.simulation else "")
    config = {"name": name, "split": a.split, "n_clients": len(cl),
              "client_names": [c["name"] for c in cl], "rounds": a.rounds,
              "local_epochs": a.local_epochs, "strategy": "FedAvg",
              "model": model, "model_note": "placeholder model (make_model)",
              "runner": runner, "seed": a.seed, "data": a.data}
    from src.tracking import start_run
    with start_run("fedavg", name, config, a.seed, base_dir=a.out,
                   register=not a.no_register) as run:
        if a.simulation:
            history = run_flower_simulation(cl, a.split, a.rounds, a.local_epochs,
                                            seed=a.seed, run=run)
            results = {"history": history}
        else:
            params, history, workers = run_fedavg(cl, a.split, a.rounds, a.local_epochs,
                                                  seed=a.seed, run=run)
            np.savez(run.dir / "global_params.npz", *params)
            results = {"history": history, "client_val_loss": {
                wk.name: wk.evaluate(params, {})[0] for wk in workers}}
        results["final_val_loss"] = history[-1]["val_loss"] if history else None
        run.finish(results)


if __name__ == "__main__":
    main()
