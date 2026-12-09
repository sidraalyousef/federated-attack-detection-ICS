"""diffc_psb + SWA with FedAvg or FedProx, run on Flower's Simulation Engine (Ray).

Same experiment as ``experiments.conv_ae_diffc_fedavg`` /
``experiments.conv_ae_diffc_fedprox`` (same data, difference channels, clients,
model, rounds, seeds, server-side SWA, per-client alarm rule and online
fine-tuning, evaluation), but run the way Flower runs federated learning:

* **ClientApp** (one virtual node per client, run by Ray workers). A client only
  reads its own data file and answers three kinds of messages:
  - ``train``: load the global weights, train ``--local-epochs`` on its own
    normal windows (with the proximal term if the server sends
    ``proximal-mu`` > 0, i.e. FedProx), send back the weights.
  - ``evaluate``: validation reconstruction loss of the global weights.
  - ``query``: the detection phase. Load the final (SWA) global model, fit the
    psb alarm rule on its own validation data, stream its own attack data with
    online fine-tuning, send back its scores (score / threshold per window).
* **ServerApp**: Flower's ``FedAvg`` or ``FedProx`` strategy runs the rounds
  (weighted average by number of windows, every client every round). An
  ``evaluate_fn`` keeps the global weights of rounds ``--swa-start``..end and
  averages them (server-side SWA). Then the server sends one ``query`` to every
  client and collects the scores.

Scoring the returned scores against the attack labels happens on the server
side of the simulation; that is evaluation, not part of the federated system.

Fowzi's ``experiments.conv_ae_diffc_flower`` is the team's FedAvg (+ personalisation)
Flower run; this script adds FedProx and runs the detection phase on the clients
(as a Flower ``query`` message) instead of on the server process.

Differences to the in-process scripts: clients can train in parallel (Ray), and
the weighted average is Flower's. With the same seed the numbers should be very
close to ``conv_ae_diffc_fedavg`` / ``conv_ae_diffc_fedprox``, not bit-identical
(float summation order, thread counts).

Needs Linux (or macOS) and the simulation extra::

    pip install "flwr[simulation]"     # installs Ray; tested with flwr 1.45, ray 2.56

Run from the repo root:

    python -m experiments.conv_ae_diffc_flower_fedprox --strategy fedavg --rounds 2 --no-register   # quick check
    python -m experiments.conv_ae_diffc_flower_fedprox --strategy fedavg --seed 0
    python -m experiments.conv_ae_diffc_flower_fedprox --strategy fedprox --mu 0.01 --seed 0

``--client-cpus`` (default 2) is the number of CPU cores each virtual client
gets; Ray runs ``cores // client-cpus`` clients at the same time.

Watch it live (second terminal):

    tensorboard --logdir experiments --reload_interval 5

Live curves (server side, per round): ``fed/train_loss/<client>``,
``fed/prox_term/<client>`` (FedProx), ``fed/val_loss[/<client>]``. After the
detection phase: ``stream/<client>/alarm_rate`` per 6 h block and ``test/...``.
Outputs: ``experiments/conv_ae_diffc_flower_fedprox/outputs/<run_id>/``; the clients'
data files are in its ``client_data/`` folder (deleted at the end unless
``--keep-client-data``).
"""
from __future__ import annotations

import shutil

import numpy as np
import torch
from flwr.app import (
    Array,
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx
from flwr.simulation import run_simulation

from experiments.conv_ae_diffc_fedavg import build_parser, check_args, load_data
from experiments.conv_ae_winners import SPLITS, metrics
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    TRAIN_STRIDE,
    WINDOW,
    make_windows,
)
from src.eval import evaluate
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.federated.fedavg import client_seed
from src.models import ConvAE, score_windows, sensor_errors, train_ae
from src.models.online import stream_scores
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_flower_fedprox"


def parse_args():
    p = build_parser(__doc__.split("\n")[0])
    p.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    p.add_argument("--mu", type=float, default=None,
                   help="FedProx proximal weight (default 0.01; only with --strategy fedprox)")
    p.add_argument("--client-cpus", type=float, default=2,
                   help="CPU cores per virtual client (Ray runs cores // this many at once)")
    p.add_argument("--client-gpus", type=float, default=0.0,
                   help="GPU share per virtual client (e.g. 0.2 = five clients share a GPU)")
    p.add_argument("--keep-client-data", action="store_true",
                   help="keep the per-client data files in the run folder")
    a = check_args(p, p.parse_args())
    if a.strategy == "fedavg" and a.mu not in (None, 0.0):
        p.error("--mu is for --strategy fedprox")
    if a.strategy == "fedprox":
        a.mu = 0.01 if a.mu is None else a.mu
        if a.mu < 0:
            p.error("--mu must be >= 0")
    else:
        a.mu = 0.0
    if a.client_cpus <= 0:
        p.error("--client-cpus must be > 0")
    return a


def run_name(strategy: str, mu: float, n_clients: int, rule: str = "S2") -> str:
    """e.g. ``Flower FedProx mu0.01 diffc_psb SWA time-5``."""
    strat = "FedAvg" if strategy == "fedavg" else f"FedProx mu{mu:g}"
    return f"Flower {strat} diffc_psb SWA {'' if rule == 'S2' else rule + ' '}time-{n_clients}"


# --------------------------------------------------------------------------- client side

_CACHE: dict[str, dict] = {}  # per Ray worker: the last data file it loaded


def _client_data(path: str) -> dict:
    """A client's own data (train, val, attack).

    A Ray worker can serve several clients one after another; it keeps only the
    last one in memory (reloading a file is fast), so memory stays at one client.
    """
    if path not in _CACHE:
        _CACHE.clear()
        z = np.load(path)
        d = {k: np.ascontiguousarray(z[k]) for k in ("train", "val", "attack")}
        d["train_w"] = make_windows(d["train"], WINDOW, TRAIN_STRIDE)
        d["val_w"] = make_windows(d["val"], WINDOW, EVAL_STRIDE)
        _CACHE[path] = d
    return _CACHE[path]


def make_client_app(cfg: dict) -> ClientApp:
    """``cfg``: ``data_files`` (one path per partition id), ``threads``, ``device``."""
    app = ClientApp()

    def setup(context: Context) -> tuple[int, dict]:
        torch.set_num_threads(cfg["threads"])
        pid = int(context.node_config["partition-id"])
        return pid, _client_data(cfg["data_files"][pid])

    def model_from(arrays: ArrayRecord, n_features: int) -> ConvAE:
        model = ConvAE(n_features=n_features, window=WINDOW)
        model.load_state_dict(arrays.to_torch_state_dict())
        return model

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        pid, data = setup(context)
        conf = msg.content["config"]
        model = model_from(msg.content["arrays"], data["train"].shape[1])
        mu = float(conf.get("proximal-mu", 0.0))  # sent by the FedProx strategy
        history = train_ae(model, data["train_w"], epochs=int(conf["local-epochs"]),
                           seed=client_seed(int(conf["seed"]), int(conf["server-round"])),
                           device=cfg["device"], verbose=False, prox_mu=mu)
        m = {"num-examples": len(data["train_w"]), "partition-id": pid,
             "train_loss": float(history[-1]["train_loss"]),
             "prox_term": float(history[-1].get("prox_term", 0.0))}
        content = RecordDict({"arrays": ArrayRecord(model.state_dict()),
                              "metrics": MetricRecord(m)})
        return Message(content, reply_to=msg)

    @app.evaluate()
    def evaluate_(msg: Message, context: Context) -> Message:
        pid, data = setup(context)
        model = model_from(msg.content["arrays"], data["train"].shape[1])
        loss = float(score_windows(model, data["val_w"][::10], device=cfg["device"]).mean())
        m = {"num-examples": len(data["val_w"]), "partition-id": pid, "eval_loss": loss}
        return Message(RecordDict({"metrics": MetricRecord(m)}), reply_to=msg)

    @app.query()
    def detect(msg: Message, context: Context) -> Message:
        """Alarm rule + online fine-tuning on this client's own data (detection phase)."""
        pid, data = setup(context)
        conf = msg.content["config"]
        n_features = data["train"].shape[1]
        model = model_from(msg.content["arrays"], n_features)
        val_loss = float(score_windows(model, data["val_w"][::10], device=cfg["device"]).mean())
        val_err = np.full((len(data["val"]), n_features), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(model, data["val_w"], device=cfg["device"])
        rows = []
        out = stream_scores(model, [data["attack"]], val_err, train_windows=data["train_w"],
                            finetune=bool(conf["finetune"]), seed=int(conf["seed"]),
                            device=cfg["device"], verbose=False, on_update=rows.append)
        ratios = ratio_to_threshold(out["scores"][0], out["thresholds"][0])
        m = {"num-examples": len(data["val_w"]), "partition-id": pid, "val_loss": val_loss,
             "alarm_rate": [float(r["alarm_rate"]) for r in rows],
             "finetune_windows": [int(r.get("n_finetune", 0)) for r in rows]}
        content = RecordDict({"scores": ArrayRecord({"ratios": Array(ratios.astype(np.float64))}),
                              "metrics": MetricRecord(m)})
        return Message(content, reply_to=msg)

    return app


# --------------------------------------------------------------------------- server side

def check_replies(replies, what: str) -> list:
    """All replies, or an error if any client failed.

    Flower's strategies drop failed clients and carry on with the rest; here a
    round with a missing client would silently change the experiment, so the
    run stops instead (most often a worker killed for lack of memory).
    """
    replies = list(replies)
    failed = [r for r in replies if r.has_error()]
    if failed:
        reason = (failed[0].error.reason or "").split(";")[0][:300]
        raise RuntimeError(f"{len(failed)} of {len(replies)} clients failed during {what}: "
                           f"{reason}. Stopping: a round without every client is not "
                           "the experiment (see --client-cpus and the VM's memory).")
    return replies


class _Logged:
    """Logs every client's reply (and the aggregate) to the run, live, each round,
    and stops the run if a client failed."""

    def __init__(self, *a, run=None, names=(), **kw):
        super().__init__(*a, **kw)
        self.run, self.names = run, list(names)

    def _per_client(self, replies, key: str, tag: str, rnd: int) -> None:
        for r in replies:
            if r.has_content() and "metrics" in r.content:
                m = r.content["metrics"]
                if key in m:
                    name = self.names[int(m["partition-id"])]
                    self.run.log_metrics(rnd, {f"{tag}/{name}": float(m[key])})

    def aggregate_train(self, server_round, replies):
        replies = check_replies(replies, f"training in round {server_round}")
        self._per_client(replies, "train_loss", "fed/train_loss", server_round)
        if getattr(self, "proximal_mu", 0.0) > 0:
            self._per_client(replies, "prox_term", "fed/prox_term", server_round)
        arrays, agg = super().aggregate_train(server_round, replies)
        if agg is not None and "train_loss" in agg:
            self.run.logger.info(f"round {server_round}  train {float(agg['train_loss']):.6f}")
        return arrays, agg

    def aggregate_evaluate(self, server_round, replies):
        replies = check_replies(replies, f"evaluation in round {server_round}")
        self._per_client(replies, "eval_loss", "fed/val_loss", server_round)
        agg = super().aggregate_evaluate(server_round, replies)
        if agg is not None and "eval_loss" in agg:
            loss = float(agg["eval_loss"])
            self.run.log_metrics(server_round, {"fed/val_loss": loss})
            self.run.logger.info(f"round {server_round}  global val {loss:.6f}")
        return agg


class LoggedFedAvg(_Logged, FedAvg):
    pass


class LoggedFedProx(_Logged, FedProx):
    pass


def make_server_app(args, run, names: list[str], n_features: int, out: dict) -> ServerApp:
    """Runs the rounds, the SWA and the detection query; puts the results in ``out``."""
    app = ServerApp()
    n = len(names)

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        torch.manual_seed(args.seed)
        start = ArrayRecord(ConvAE(n_features=n_features, window=WINDOW).state_dict())
        kw = {"min_train_nodes": n, "min_evaluate_nodes": n, "min_available_nodes": n,
              "run": run, "names": names}
        strategy = (LoggedFedProx(proximal_mu=args.mu, **kw) if args.strategy == "fedprox"
                    else LoggedFedAvg(**kw))

        swa = {"sum": None, "n": 0}

        def keep_for_swa(server_round: int, arrays: ArrayRecord):
            # Called by the strategy with the global weights after every round.
            if server_round >= args.swa_start:
                state = {k: v.detach().cpu().double() for k, v in arrays.to_torch_state_dict().items()}
                swa["sum"] = state if swa["sum"] is None else {
                    k: swa["sum"][k] + state[k] for k in state}
                swa["n"] += 1

        strategy.start(grid=grid, initial_arrays=start, num_rounds=args.rounds,
                       train_config=ConfigRecord({"local-epochs": args.local_epochs,
                                                  "seed": args.seed}),
                       evaluate_fn=keep_for_swa)

        final = {k: (v / swa["n"]).float() for k, v in swa["sum"].items()}
        torch.save(final, run.dir / "global_swa.pt")
        run.logger.info(f"SWA of rounds {args.swa_start}-{args.rounds} ({swa['n']} models); "
                        "detection phase on every client ...")

        content = RecordDict({"arrays": ArrayRecord(final),
                              "config": ConfigRecord({"seed": args.seed,
                                                      "finetune": int(not args.no_finetune)})})
        msgs = [Message(content=content, dst_node_id=node_id,
                        message_type=MessageType.QUERY, group_id="detect")
                for node_id in grid.get_node_ids()]
        ratios, swa_val = {}, {}
        for reply in grid.send_and_receive(msgs):
            if reply.has_error():
                raise RuntimeError(f"client failed in the detection phase: {reply.error}")
            m = reply.content["metrics"]
            name = names[int(m["partition-id"])]
            ratios[name] = reply.content["scores"]["ratios"].numpy()
            swa_val[name] = (float(m["val_loss"]), int(m["num-examples"]))
            for block, (rate, nft) in enumerate(zip(m["alarm_rate"], m["finetune_windows"]), 1):
                run.log_metrics(block, {f"stream/{name}/alarm_rate": rate,
                                        f"stream/{name}/finetune_windows": nft})
            run.logger.info(f"{name}: detection done ({len(m['alarm_rate'])} blocks)")
        missing = set(names) - set(ratios)
        if missing:
            raise RuntimeError(f"no detection reply from {sorted(missing)}")
        mean = sum(v * k for v, k in swa_val.values()) / sum(k for _, k in swa_val.values())
        run.logger.info(f"SWA model: val {mean:.6f}")
        out["ratios"] = [ratios[nm] for nm in names]
        out["results"] = {"swa_val_loss": mean,
                          "swa_client_val_loss": {k: v for k, (v, _) in swa_val.items()}}

    return app


# --------------------------------------------------------------------------- evaluation

def report(ratios, clients, args, run, results) -> None:
    """Score the clients' returned scores against the labels, log, and finish ``run``."""
    per_client = {}
    for r, c in zip(ratios, clients):
        s, y, g = points_from_clients([r], [c])
        if y.any():
            m = metrics(s, y, g, [c["name"]])
        else:  # no attacks (C4): only false alarms mean anything
            res = evaluate(s, y, 1.0)
            m = {"fpr": res["fpr"], "n_false_alarms": res["n_false_alarms"]}
        per_client[c["name"]] = m
        run.log_metrics(args.rounds, scalars(m, f"test/{c['name']}/"))
        run.logger.info(f"{c['name']}: " + ", ".join(
            f"{k} {v:.3f}" for k, v in scalars(m).items() if k in ("raw_f1", "fpr", "attacks")))

    scores, labels, groups = points_from_clients(ratios, clients)
    np.savez_compressed(run.dir / "scores.npz", scores=scores.astype(np.float32),
                        labels=labels, groups=groups)
    splits = SPLITS if args.clients == 5 else {"whole file": [c["name"] for c in clients]}
    by_split = {k: metrics(scores, labels, groups, v) for k, v in splits.items()}
    for k, m in by_split.items():
        run.log_metrics(args.rounds, scalars(m, f"test/{k.split(' ')[0]}/"))
        run.logger.info(f"{k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    run.finish({**results, "pooled": pooled_evaluate(scores, labels, groups, 1.0),
                "splits": by_split, "per_client": per_client})


# --------------------------------------------------------------------------- main

def main():
    args = parse_args()
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    clients = split_clients(d, n_clients=args.clients)
    names = [c["name"] for c in clients]
    name = run_name(args.strategy, args.mu, args.clients, args.diff_rule)
    config = {"name": name, "model": "ConvAE", "split": "time", "n_clients": args.clients,
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "diff_channels": [f for f in d["features"] if f.startswith(f"d{d['diff_lag']}_")],
              "rounds": args.rounds, "local_epochs": args.local_epochs,
              "swa_start": args.swa_start, "swa": "server, over global weights",
              "finetune": not args.no_finetune, "alarm_rule": "psb, fitted per client",
              "strategy": "FedProx" if args.strategy == "fedprox" else "FedAvg",
              "mu": args.mu, "runner": "flower-simulation (Ray)",
              "client_cpus": args.client_cpus, "client_gpus": args.client_gpus,
              "seed": args.seed, "device": args.device, "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        run.logger.info(f"live view: tensorboard --logdir {run.dir / 'tb'} --reload_interval 5")
        # Each client's data goes in its own file; a client only ever opens its own.
        data_dir = run.dir / "client_data"
        data_dir.mkdir()
        files = []
        for c in clients:
            path = data_dir / f"{c['name']}.npz"
            np.savez(path, train=c["train"], val=c["val"], attack=c["attack"])
            files.append(str(path.resolve()))

        device = args.device or ("cuda" if args.client_gpus > 0 and torch.cuda.is_available()
                                 else "cpu")
        client_app = make_client_app({"data_files": files, "device": device,
                                      "threads": max(1, int(args.client_cpus))})
        out: dict = {}
        server_app = make_server_app(args, run, names, int(d["train"].shape[1]), out)
        run_simulation(server_app=server_app, client_app=client_app,
                       num_supernodes=len(clients),
                       backend_config={"client_resources": {"num_cpus": args.client_cpus,
                                                            "num_gpus": args.client_gpus}})
        if "ratios" not in out:
            raise RuntimeError("the Flower simulation ended without results; see the log above")
        if not args.keep_client_data:
            shutil.rmtree(data_dir, ignore_errors=True)
        report(out["ratios"], clients, args, run, out["results"])


if __name__ == "__main__":
    main()
