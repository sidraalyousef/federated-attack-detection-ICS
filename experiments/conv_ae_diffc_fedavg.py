"""diffc_psb + SWA trained with FedAvg on the by-time (horizontal) client split.

Same model and alarm rule as ``diffc`` in ``experiments.conv_ae_winners``, with:

* **Channels:** ``--diff-rule`` picks which sensors get a lag-10 difference
  channel (``experiments.conv_ae_winners.data_for``). ``S2`` (default) uses the
  SWaT tag names (LIT + FIT): 43 + 12 = 55 channels. ``D1`` / ``D2`` infer the
  channel kinds from the training data (``src.data_loaders.channel_profile``),
  so they work on any dataset; on SWaT, D1 gives 43 + 25 = 68 channels. The
  model size follows the data. **On HAI, run with ``--diff-rule D1``** (frozen
  recipe, see ``experiments/conv_ae_winners/RESULTS_generic.md``): S2 needs
  SWaT tag names.
* **Training:** FedAvg over the time clients. Each round every client trains the
  global ``ConvAE(n_channels)`` on its own normal windows; the server averages the
  weights, weighted by the number of windows.
* **SWA:** applied on the server, to the global weights of the later rounds
  (default: the second half). ``train_ae(weight_avg="swa")`` with one local
  epoch would average a single snapshot, i.e. do nothing.
* **Alarm rule and online fine-tuning:** per client. Each client starts from the
  global model, fits its bars and threshold on its own validation data and
  streams its own attack data. Nothing is shared during streaming.

Simulation shortcuts: the min-max scaler and the difference scale are fitted on
the joined training data (what clients would get by sharing only their min/max),
and differences are computed before the split. ``--scaler client`` fits both on
each client's own training data instead (``src.data_loaders.client_scaler``).

The centralized ``diffc`` numbers stream one model through C1-C5 in order, so
they are not a like-for-like comparison with per-client streaming.

Run from the repo root:

    python -m experiments.conv_ae_diffc_fedavg --rounds 2 --no-register   # quick check
    python -m experiments.conv_ae_diffc_fedavg --seed 0                   # full run
    python -m experiments.conv_ae_diffc_fedavg --seed 0 --diff-rule D1    # name-free channels

Watch it live (second terminal):

    tensorboard --logdir experiments/conv_ae_diffc_fedavg --reload_interval 5

Live curves: ``fed/train_loss/<client>`` and ``fed/val_loss[/<client>]`` per
round; ``stream/<client>/alarm_rate`` and ``.../finetune_windows`` per 6 h block;
``test/<client>/...`` as each client finishes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from flwr.server.strategy.aggregate import aggregate

from experiments.conv_ae_winners import SPLITS, data_for, metrics
from src.data_loaders.client_scaler import add_scaler_arg, apply_scaler, scaler_tag
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    TRAIN_STRIDE,
    WINDOW,
    make_windows,
    prepare_swat,
)
from src.eval import evaluate
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import pooled_evaluate
from src.federated.fedavg import client_seed
from src.models import (
    ConvAE,
    get_parameters,
    score_windows,
    sensor_errors,
    set_parameters,
    train_ae,
)
from src.models.online import stream_scores
from src.tracking import scalars, start_run

EXPERIMENT = "conv_ae_diffc_fedavg"


def build_parser(description: str) -> argparse.ArgumentParser:
    """Command-line options shared with ``experiments.conv_ae_diffc_fedprox``."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--clients", type=int, default=5, choices=(3, 5))
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--swa-start", type=int, default=None,
                   help="first round whose global weights are averaged (default rounds//2+1)")
    p.add_argument("--no-finetune", action="store_true", help="no online fine-tuning")
    p.add_argument("--diff-rule", default="S2", choices=["S2", "D1", "D2"],
                   help="difference channels: S2 (SWaT tag names, default) or D1/D2 "
                        "(kinds inferred from training data; D1 is the frozen HAI recipe)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    add_scaler_arg(p)
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    return p


def check_args(p: argparse.ArgumentParser, a: argparse.Namespace) -> argparse.Namespace:
    if a.rounds < 1 or a.local_epochs < 1:
        p.error("--rounds and --local-epochs must be at least 1")
    if a.swa_start is None:
        a.swa_start = a.rounds // 2 + 1
    if not 1 <= a.swa_start <= a.rounds:
        p.error("--swa-start must be between 1 and --rounds")
    return a


def parse_args():
    p = build_parser(__doc__.split("\n")[0])
    return check_args(p, p.parse_args())


def load_data(raw_dir, rule: str = "S2") -> dict:
    """SWaT with the difference channels of ``rule`` added (see ``data_for``)."""
    return data_for("diffc", prepare_swat(raw_dir), rule=rule)


def run_name(n_clients: int, rule: str = "S2") -> str:
    """S2 keeps the old name, other rules add theirs (``FedAvg diffc_psb SWA D1 time-5``)."""
    return f"FedAvg diffc_psb SWA {'' if rule == 'S2' else rule + ' '}time-{n_clients}"


def train_federated(clients, args, run, prox_mu: float = 0.0):
    """FedAvg + server-side SWA. Returns the averaged global model.

    ``prox_mu > 0`` turns local training into FedProx (``train_ae(prox_mu=...)``);
    the server side (weighted average, SWA) is the same."""
    torch.manual_seed(args.seed)
    n_features = clients[0]["train"].shape[1]
    model = ConvAE(n_features=n_features, window=WINDOW)
    train_w = [make_windows(c["train"], WINDOW, TRAIN_STRIDE) for c in clients]
    val_w = [make_windows(c["val"], WINDOW, EVAL_STRIDE) for c in clients]
    global_params = get_parameters(model)
    swa_sum, swa_n = None, 0

    def val_losses(params):
        set_parameters(model, params)
        losses = [float(score_windows(model, w[::10], device=args.device).mean()) for w in val_w]
        mean = float(np.average(losses, weights=[len(w) for w in val_w]))
        return mean, {c["name"]: l for c, l in zip(clients, losses)}

    for rnd in range(1, args.rounds + 1):
        results = []
        for c, w in zip(clients, train_w):
            set_parameters(model, global_params)
            history = train_ae(model, w, epochs=args.local_epochs,
                               seed=client_seed(args.seed, rnd), device=args.device,
                               verbose=False, prox_mu=prox_mu)
            results.append((get_parameters(model), len(w)))
            loss = history[-1]["train_loss"]
            prox = history[-1].get("prox_term")
            run.log_metrics(rnd, {f"fed/train_loss/{c['name']}": loss,
                                  f"fed/prox_term/{c['name']}": prox})
            run.logger.info(f"round {rnd}/{args.rounds}  {c['name']}  train {loss:.6f}"
                            + (f"  prox {prox:.2e}" if prox is not None else ""))
        global_params = aggregate(results)
        mean, per_client = val_losses(global_params)
        run.log_metrics(rnd, {"fed/val_loss": mean,
                              **{f"fed/val_loss/{k}": v for k, v in per_client.items()}})
        run.logger.info(f"round {rnd}/{args.rounds}  global val {mean:.6f}")
        if rnd >= args.swa_start:
            if swa_sum is None:
                swa_sum = [p.astype(np.float64) for p in global_params]
            else:
                swa_sum = [s + p for s, p in zip(swa_sum, global_params)]
            swa_n += 1

    final = [(s / swa_n).astype(np.float32) for s in swa_sum]
    mean, per_client = val_losses(final)
    run.logger.info(f"SWA of rounds {args.swa_start}-{args.rounds}: val {mean:.6f}")
    set_parameters(model, final)
    torch.save(model.state_dict(), run.dir / "global_swa.pt")
    return model, {"swa_val_loss": mean, "swa_client_val_loss": per_client}


def stream_client(global_state, client, args, run):
    """One client's alarm rule + online fine-tuning. Returns score / threshold per window."""
    name = client["name"]
    n_features = client["train"].shape[1]
    latent = global_state["encoder.4.weight"].shape[0]  # the size the weights were trained with
    model = ConvAE(n_features=n_features, window=WINDOW, latent=latent)
    model.load_state_dict(global_state)
    val_err = np.full((len(client["val"]), n_features), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(
        model, make_windows(client["val"], WINDOW, EVAL_STRIDE), device=args.device)
    block = 0

    def on_update(row):
        nonlocal block
        block += 1
        run.log_metrics(block, {f"stream/{name}/alarm_rate": row["alarm_rate"],
                                f"stream/{name}/finetune_windows": row.get("n_finetune")})
        run.logger.info(f"{name}  block {block}  seconds {row['start']}-{row['end']}  "
                        f"alarms {row['alarm_rate']:.1%}"
                        + ("  fine-tuned" if row.get("updated") else ""))

    out = stream_scores(model, [client["attack"]], val_err,
                        train_windows=make_windows(client["train"], WINDOW, TRAIN_STRIDE),
                        finetune=not args.no_finetune, seed=args.seed, device=args.device,
                        verbose=False, on_update=on_update, q=getattr(args, "q", 99.0))
    torch.save(model.state_dict(), run.dir / f"{name}_after_stream.pt")
    return ratio_to_threshold(out["scores"][0], out["thresholds"][0])


def main():
    args = parse_args()
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    n_diff = len(d["features"]) - len(d["diff_scale"])
    print(f"diff rule {args.diff_rule}: {n_diff} sensors + {len(d['diff_scale'])} differences "
          f"= {d['train'].shape[1]} channels", flush=True)
    clients = split_clients(d, n_clients=args.clients)
    clients = apply_scaler(clients, d, args.scaler)
    name = run_name(args.clients, args.diff_rule) + scaler_tag(args.scaler)
    config = {"name": name, "model": "ConvAE", "split": "time", "n_clients": args.clients,
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "diff_channels": [f for f in d["features"] if f.startswith(f"d{d['diff_lag']}_")],
              "rounds": args.rounds,
              "local_epochs": args.local_epochs, "swa_start": args.swa_start,
              "swa": "server, over global weights", "finetune": not args.no_finetune,
              "alarm_rule": "psb, fitted per client", "strategy": "FedAvg",
              "scaler": args.scaler, "seed": args.seed, "device": args.device, "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        run.logger.info(f"live view: tensorboard --logdir {run.dir / 'tb'} --reload_interval 5")
        model, results = train_federated(clients, args, run)
        evaluate_clients(model, clients, args, run, results)


def evaluate_clients(model, clients, args, run, results):
    """Stream every client from the final global model, log and save the metrics,
    and finish ``run``. Shared with ``experiments.conv_ae_diffc_fedprox``."""
    ratios, per_client = [], {}
    for c in clients:
        r = stream_client(model.state_dict(), c, args, run)
        ratios.append(r)
        s, y, g = points_from_clients([r], [c])
        if y.any():
            m = metrics(s, y, g, [c["name"]])
        else:  # no attacks (C4): only false alarms mean anything
            res = evaluate(s, y, 1.0)
            m = {"fpr": res["fpr"], "n_false_alarms": res["n_false_alarms"]}
        per_client[c["name"]] = m
        run.log_metrics(args.rounds, scalars(m, f"test/{c['name']}/"))
        run.logger.info(f"{c['name']} done: " + ", ".join(
            f"{k} {v:.3f}" for k, v in scalars(m).items() if k in ("raw_f1", "fpr", "attacks")))

    scores, labels, groups = points_from_clients(ratios, clients)
    np.savez_compressed(run.dir / "scores.npz", scores=scores.astype(np.float32),
                        labels=labels, groups=groups)
    # C1 / C2-C5 grouping is defined for the 5-client split only.
    splits = SPLITS if args.clients == 5 else {"whole file": [c["name"] for c in clients]}
    by_split = {k: metrics(scores, labels, groups, v) for k, v in splits.items()}
    for k, m in by_split.items():
        tag = k.split(" ")[0]
        run.log_metrics(args.rounds, scalars(m, f"test/{tag}/"))
        run.logger.info(f"{k}: raw F1 {m['raw_f1']:.3f}  false alarms {m['fpr']:.2%}  "
                        f"attacks {m['attacks']}/{m['n_attacks']}")
    run.finish({**results, "pooled": pooled_evaluate(scores, labels, groups, 1.0),
                "splits": by_split, "per_client": per_client})


if __name__ == "__main__":
    main()
