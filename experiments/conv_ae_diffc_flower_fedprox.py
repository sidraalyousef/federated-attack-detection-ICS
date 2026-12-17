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

Client splits (``--split``):

* ``time`` (default): ``split_clients``, 5 clients C1-C5, each a stretch of time
  with all channels. The whole ``ConvAE`` is shared.
* ``stage``: ``split_clients_by_stage``, 5 clients S1, S2, S3+6, S4, S5, each a
  plant stage with only its own channels (difference channels go with their
  sensor's stage), over the whole recording. The model is ``StageConvAE``: the
  first and last convolution (the layers that touch the channels) stay on the
  client, the rest is shared and averaged; FedProx's proximal term only covers
  the shared part. Server-side SWA averages the shared part; each client averages
  its own sensor layers over the same rounds. Every stage streams the whole
  attack file; the plant raises an alarm when any stage is above its own
  threshold (``src.eval.vertical``). That plant-wide score is reported on the
  same C1 / C2-C5 periods as the time split, plus per-stage results.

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
    python -m experiments.conv_ae_diffc_flower_fedprox --split stage --strategy fedavg --seed 0
    python -m experiments.conv_ae_diffc_flower_fedprox --split stage --strategy fedprox --mu 0.01 --seed 0

``--client-cpus`` (default 2) is the number of CPU cores each virtual client
gets; Ray runs ``cores // client-cpus`` clients at the same time.

``--personalize-epochs N`` (default 0 = off; works for both splits): before the
detection phase each client trains the final (SWA) model for N more epochs on its
own normal windows, all layers, no proximal term. Same step as in
``experiments.conv_ae_diffc_flower``. The alarm rule is then fitted on the
personalised model's validation errors. ``--from-run`` skips the training rounds and
starts from a finished run's saved weights, to try other values of N quickly::

    python -m experiments.conv_ae_diffc_flower_fedprox --split stage --strategy fedavg --seed 0 --personalize-epochs 3
    python -m experiments.conv_ae_diffc_flower_fedprox --split stage --strategy fedavg --seed 0 --personalize-epochs 1 \
        --from-run experiments/conv_ae_diffc_flower_fedprox/outputs/<run>

Watch it live (second terminal):

    tensorboard --logdir experiments --reload_interval 5

Live curves (server side, per round): ``fed/train_loss/<client>``,
``fed/prox_term/<client>`` (FedProx), ``fed/val_loss[/<client>]``. After the
detection phase: ``stream/<client>/alarm_rate`` per 6 h block and ``test/...``.
Outputs: ``experiments/conv_ae_diffc_flower_fedprox/outputs/<run_id>/``; the clients'
data files are in its ``client_data/`` folder (deleted at the end unless
``--keep-client-data``). ``client_weights/<client>.pt`` is each client's SWA model
before personalisation, its own local layers included (written by the client itself;
the server only ever gets the shared layers, ``global_swa.pt``).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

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
from src.data_loaders.client_scaler import apply_scaler, scaler_tag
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
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.eval.vertical import evaluate_any_alarm, evaluate_stages, points_from_stages
from src.federated.fedavg import client_seed
from src.models import (
    ConvAE,
    StageConvAE,
    local_keys,
    score_windows,
    sensor_errors,
    shared_keys,
    train_ae,
)
from src.models.online import stream_scores
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_flower_fedprox"


def parse_args():
    p = build_parser(__doc__.split("\n")[0])
    p.add_argument("--split", choices=["time", "stage"], default="time",
                   help="time: clients C1-C5 by time; "
                        "stage: clients S1, S2, S3+6, S4, S5 by plant stage")
    p.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    p.add_argument("--mu", type=float, default=None,
                   help="FedProx proximal weight (default 0.01; only with --strategy fedprox)")
    p.add_argument("--client-cpus", type=float, default=2,
                   help="CPU cores per virtual client (Ray runs cores // this many at once)")
    p.add_argument("--client-gpus", type=float, default=0.0,
                   help="GPU share per virtual client (e.g. 0.2 = five clients share a GPU)")
    p.add_argument("--keep-client-data", action="store_true",
                   help="keep the per-client data files in the run folder")
    p.add_argument("--personalize-epochs", type=int, default=0,
                   help="after the rounds, each client trains the final model this many "
                        "epochs on its own normal windows before detection (0 = off)")
    p.add_argument("--from-run", type=Path, default=None,
                   help="skip the training rounds: start from this finished run's folder "
                        "(same settings; it needs client_weights/)")
    a = check_args(p, p.parse_args())
    if a.personalize_epochs < 0:
        p.error("--personalize-epochs must be 0 or more")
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


def run_name(strategy: str, mu: float, n_clients: int, rule: str = "S2",
             split: str = "time", merged: str = "", personalize: int = 0) -> str:
    """e.g. ``Flower FedProx mu0.01 diffc_psb SWA time-5`` or ``... SWA stage-5-S3+6``.

    ``merged``: ``merged_stages_tag(clients)``, so other stage groupings get other names.
    ``personalize`` > 0 adds e.g. `` pers3``.
    """
    strat = "FedAvg" if strategy == "fedavg" else f"FedProx mu{mu:g}"
    return (f"Flower {strat} diffc_psb SWA {'' if rule == 'S2' else rule + ' '}"
            f"{split}-{n_clients}{merged}" + (f" pers{personalize}" if personalize else ""))


# Settings that decide the trained weights: --from-run needs the same ones.
_TRAIN_KEYS = ("split", "client_names", "client_channels", "diff_rule", "diff_channels",
               "rounds", "local_epochs", "swa_start", "strategy", "mu", "scaler", "seed")


def check_from_run(folder: Path, config: dict) -> None:
    """Raise unless ``folder`` is a run with saved weights and the same training settings."""
    files = [folder / "config.json", folder / "global_swa.pt",
             *(folder / "client_weights" / f"{n}.pt" for n in config["client_names"])]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"--from-run: missing {missing} (runs made before "
                                "--personalize-epochs existed did not save client weights)")
    old = json.loads(files[0].read_text())["config"]
    old.setdefault("scaler", "global")  # runs made before --scaler existed
    diff = {k: (old.get(k), config[k]) for k in _TRAIN_KEYS if old.get(k) != config[k]}
    if diff:
        raise ValueError(f"--from-run: other training settings (that run, this run): {diff}")


def model_class(split: str):
    """``ConvAE`` (all layers shared) for the time split, ``StageConvAE`` for the stage split."""
    return StageConvAE if split == "stage" else ConvAE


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


def _part(state: dict, keys) -> dict:
    return {k: state[k] for k in keys}


def make_client_app(cfg: dict) -> ClientApp:
    """``cfg``: ``data_files`` (one path per partition id), ``threads``, ``device``,
    ``split``, ``seed``, ``weight_files`` (one path per partition id: where a client
    saves its final model before personalisation) and ``load_weights`` (True: read that
    model from ``weight_files`` instead, the rounds were skipped).

    With the stage split a client's local layers (``local_keys``) never leave it:
    they are kept in ``context.state`` between rounds (``local``), with their
    running SWA sum (``local_swa``) from round ``swa-start`` on.
    """
    app = ClientApp()
    model_cls = model_class(cfg["split"])

    def setup(context: Context) -> tuple[int, dict]:
        torch.set_num_threads(cfg["threads"])
        pid = int(context.node_config["partition-id"])
        return pid, _client_data(cfg["data_files"][pid])

    def model_from(arrays: ArrayRecord, n_features: int, pid: int, context: Context,
                   use_swa: bool = False) -> ConvAE:
        """The server's shared weights + this client's own local layers (if any)."""
        torch.manual_seed(client_seed(cfg["seed"], pid))  # first-round local layers
        model = model_cls(n_features=n_features, window=WINDOW)
        lk = local_keys(model)
        state = model.state_dict()
        state.update(arrays.to_torch_state_dict())
        if lk and "local" in context.state:
            if use_swa and "local_swa" in context.state:
                n = float(context.state["local_swa_n"]["n"])
                local = {k: (v / n).float() for k, v in
                         context.state["local_swa"].to_torch_state_dict().items()}
            else:
                local = context.state["local"].to_torch_state_dict()
            state.update(local)
        model.load_state_dict(state)
        return model

    def keep_local(model: ConvAE, context: Context, rnd: int, swa_start: int) -> None:
        lk = local_keys(model)
        if not lk:
            return
        local = {k: v.detach().cpu() for k, v in _part(model.state_dict(), lk).items()}
        context.state["local"] = ArrayRecord(local)
        if rnd >= swa_start:
            add = {k: v.double() for k, v in local.items()}
            if "local_swa" in context.state:
                old = context.state["local_swa"].to_torch_state_dict()
                add = {k: old[k] + add[k] for k in add}
                n = int(context.state["local_swa_n"]["n"]) + 1
            else:
                n = 1
            context.state["local_swa"] = ArrayRecord(add)
            context.state["local_swa_n"] = ConfigRecord({"n": n})

    def shared_record(model: ConvAE) -> ArrayRecord:
        return ArrayRecord(_part(model.state_dict(), shared_keys(model)))

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        pid, data = setup(context)
        conf = msg.content["config"]
        model = model_from(msg.content["arrays"], data["train"].shape[1], pid, context)
        mu = float(conf.get("proximal-mu", 0.0))  # sent by the FedProx strategy
        history = train_ae(model, data["train_w"], epochs=int(conf["local-epochs"]),
                           seed=client_seed(int(conf["seed"]), int(conf["server-round"])),
                           device=cfg["device"], verbose=False, prox_mu=mu)
        m = {"num-examples": len(data["train_w"]), "partition-id": pid,
             "train_loss": float(history[-1]["train_loss"]),
             "prox_term": float(history[-1].get("prox_term", 0.0))}
        keep_local(model, context, int(conf["server-round"]), int(conf["swa-start"]))
        content = RecordDict({"arrays": shared_record(model), "metrics": MetricRecord(m)})
        return Message(content, reply_to=msg)

    @app.evaluate()
    def evaluate_(msg: Message, context: Context) -> Message:
        pid, data = setup(context)
        model = model_from(msg.content["arrays"], data["train"].shape[1], pid, context)
        loss = float(score_windows(model, data["val_w"][::10], device=cfg["device"]).mean())
        m = {"num-examples": len(data["val_w"]), "partition-id": pid, "eval_loss": loss}
        return Message(RecordDict({"metrics": MetricRecord(m)}), reply_to=msg)

    @app.query()
    def detect(msg: Message, context: Context) -> Message:
        """Alarm rule + online fine-tuning on this client's own data (detection phase)."""
        pid, data = setup(context)
        conf = msg.content["config"]
        n_features = data["train"].shape[1]
        model = model_from(msg.content["arrays"], n_features, pid, context, use_swa=True)
        if cfg["load_weights"]:
            model.load_state_dict(torch.load(cfg["weight_files"][pid], map_location="cpu"))
        else:
            torch.save(model.state_dict(), cfg["weight_files"][pid])
        val_loss = float(score_windows(model, data["val_w"][::10], device=cfg["device"]).mean())
        pers_val_loss = val_loss
        if int(conf["personalize-epochs"]) > 0:
            # Own normal windows only. Before val_err: the alarm rule must be fitted on
            # the personalised model's errors.
            train_ae(model, data["train_w"], epochs=int(conf["personalize-epochs"]),
                     seed=client_seed(int(conf["seed"]), 0), device=cfg["device"], verbose=False)
            pers_val_loss = float(score_windows(model, data["val_w"][::10],
                                                device=cfg["device"]).mean())
        val_err = np.full((len(data["val"]), n_features), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(model, data["val_w"], device=cfg["device"])
        rows = []
        out = stream_scores(model, [data["attack"]], val_err, train_windows=data["train_w"],
                            finetune=bool(conf["finetune"]), seed=int(conf["seed"]),
                            device=cfg["device"], verbose=False, on_update=rows.append)
        ratios = ratio_to_threshold(out["scores"][0], out["thresholds"][0])
        m = {"num-examples": len(data["val_w"]), "partition-id": pid, "val_loss": val_loss,
             "pers_val_loss": pers_val_loss,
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
        m0 = model_class(args.split)(n_features=n_features, window=WINDOW)
        start = ArrayRecord(_part(m0.state_dict(), shared_keys(m0)))  # shared part only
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

        if args.from_run:
            final = torch.load(args.from_run / "global_swa.pt", map_location="cpu")
            run.logger.info(f"training rounds skipped: weights from {args.from_run}")
        else:
            strategy.start(grid=grid, initial_arrays=start, num_rounds=args.rounds,
                           train_config=ConfigRecord({"local-epochs": args.local_epochs,
                                                      "seed": args.seed,
                                                      "swa-start": args.swa_start}),
                           evaluate_fn=keep_for_swa)
            final = {k: (v / swa["n"]).float() for k, v in swa["sum"].items()}
            run.logger.info(f"SWA of rounds {args.swa_start}-{args.rounds} ({swa['n']} models); "
                            "detection phase on every client ...")
        torch.save(final, run.dir / "global_swa.pt")

        content = RecordDict({"arrays": ArrayRecord(final),
                              "config": ConfigRecord({"seed": args.seed,
                                                      "personalize-epochs": args.personalize_epochs,
                                                      "finetune": int(not args.no_finetune)})})
        msgs = [Message(content=content, dst_node_id=node_id,
                        message_type=MessageType.QUERY, group_id="detect")
                for node_id in grid.get_node_ids()]
        ratios, swa_val, pers_val = {}, {}, {}
        for reply in grid.send_and_receive(msgs):
            if reply.has_error():
                raise RuntimeError(f"client failed in the detection phase: {reply.error}")
            m = reply.content["metrics"]
            name = names[int(m["partition-id"])]
            ratios[name] = reply.content["scores"]["ratios"].numpy()
            swa_val[name] = (float(m["val_loss"]), int(m["num-examples"]))
            pers_val[name] = float(m["pers_val_loss"])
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
        if args.personalize_epochs > 0:
            out["results"]["personalized_client_val_loss"] = pers_val
            for k, v in pers_val.items():
                run.log_metrics(args.rounds, {f"val_loss/global/{k}": swa_val[k][0],
                                              f"val_loss/personalized/{k}": v})
                run.logger.info(f"{k}: val loss global {swa_val[k][0]:.6f}  "
                                f"personalized {v:.6f}")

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


def report_stage(ratios, clients, d, args, run, results) -> None:
    """Stage split: plant alarm = any stage above its own threshold.

    Reported on the C1 / C2-C5 / whole-file periods of the 5-client time split
    (same seconds as the time-split runs), plus each stage on its own.
    """
    labels = np.asarray(clients[0]["attack_labels"])
    stage_pts = points_from_stages(ratios, clients)          # {stage: score / threshold}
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
        run.log_metrics(args.rounds, scalars(m, f"test/{name}/"))
        run.logger.info(f"{name} alone: recall {m['raw_recall']:.3f}  false alarms "
                        f"{m['fpr']:.2%}  attacks {m['n_segments_detected']}")

    by_split = {k: metrics(plant, labels, groups, v) for k, v in SPLITS.items()}
    for k, m in by_split.items():
        run.log_metrics(args.rounds, scalars(m, f"test/{k.split(' ')[0]}/"))
        run.logger.info(f"plant, {k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    plant_res = evaluate_any_alarm(stage_pts, labels, 1.0)
    run.logger.info("alarms per stage (false alarms): " + ", ".join(
        f"{k} {plant_res['stage_alarms'][k]} ({plant_res['stage_false_alarms'][k]})"
        for k in stage_pts))
    run.finish({**results, "pooled": plant_res, "splits": by_split, "per_stage": per_stage})


# --------------------------------------------------------------------------- main

def main():
    args = parse_args()
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    if args.split == "stage":
        clients = split_clients_by_stage(d)
    else:
        clients = split_clients(d, n_clients=args.clients)
    clients = apply_scaler(clients, d, args.scaler)
    names = [c["name"] for c in clients]
    name = run_name(args.strategy, args.mu, len(clients), args.diff_rule, args.split,
                    merged_stages_tag(clients), args.personalize_epochs) + scaler_tag(args.scaler)
    config = {"name": name, "model": model_class(args.split).__name__, "split": args.split,
              "n_clients": len(clients), "client_names": names,
              "client_channels": {c["name"]: int(c["train"].shape[1]) for c in clients},
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "diff_channels": [f for f in d["features"] if f.startswith(f"d{d['diff_lag']}_")],
              "rounds": args.rounds, "local_epochs": args.local_epochs,
              "swa_start": args.swa_start, "swa": "server, over global weights",
              "finetune": not args.no_finetune, "alarm_rule": "psb, fitted per client",
              "strategy": "FedProx" if args.strategy == "fedprox" else "FedAvg",
              "mu": args.mu, "runner": "flower-simulation (Ray)",
              "client_cpus": args.client_cpus, "client_gpus": args.client_gpus,
              "personalize_epochs": args.personalize_epochs,
              "from_run": str(args.from_run) if args.from_run else None,
              "scaler": args.scaler, "seed": args.seed, "device": args.device, "data": args.raw_dir}
    if args.from_run:
        check_from_run(args.from_run, config)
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

        weights_dir = run.dir / "client_weights"
        if args.from_run:
            weights_dir = args.from_run / "client_weights"
        else:
            weights_dir.mkdir()

        device = args.device or ("cuda" if args.client_gpus > 0 and torch.cuda.is_available()
                                 else "cpu")
        client_app = make_client_app({"data_files": files, "device": device,
                                      "threads": max(1, int(args.client_cpus)),
                                      "split": args.split, "seed": args.seed,
                                      "weight_files": [str((weights_dir / f"{n}.pt").resolve())
                                                       for n in names],
                                      "load_weights": args.from_run is not None})
        out: dict = {}
        server_app = make_server_app(args, run, names, int(clients[0]["train"].shape[1]), out)
        run_simulation(server_app=server_app, client_app=client_app,
                       num_supernodes=len(clients),
                       backend_config={"client_resources": {"num_cpus": args.client_cpus,
                                                            "num_gpus": args.client_gpus}})
        if "ratios" not in out:
            raise RuntimeError("the Flower simulation ended without results; see the log above")
        if not args.keep_client_data:
            shutil.rmtree(data_dir, ignore_errors=True)
        if args.split == "stage":
            report_stage(out["ratios"], clients, d, args, run, out["results"])
        else:
            report(out["ratios"], clients, args, run, out["results"])


if __name__ == "__main__":
    main()
