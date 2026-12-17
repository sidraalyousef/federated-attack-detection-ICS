"""diffc_psb + SWA trained with FedProx on the by-time (horizontal) client split.

Identical to ``experiments.conv_ae_diffc_fedavg`` (same data, difference
channels, clients, model, rounds, seeds, server-side SWA, per-client alarm rule
and online fine-tuning, evaluation), except for local training: each client
minimises

    reconstruction MSE + mu / 2 * ||w - w_global||^2

where ``w_global`` is the global model it received that round (Li et al. 2020,
"Federated Optimization in Heterogeneous Networks"). The extra term keeps a
client's update close to the global model. The server still takes the plain
weighted average. With ``--mu 0`` this is exactly the FedAvg run (same seed and
``--diff-rule`` -> same numbers), which is a useful sanity check.

Run from the repo root:

    python -m experiments.conv_ae_diffc_fedprox --rounds 2 --no-register        # quick check
    python -m experiments.conv_ae_diffc_fedprox --mu 0.01 --seed 0              # full run
    python -m experiments.conv_ae_diffc_fedprox --mu 0.01 --seed 0 --diff-rule D1

Watch it live (second terminal):

    tensorboard --logdir experiments --reload_interval 5

(``--logdir experiments`` shows FedAvg and FedProx runs side by side.) Extra
curve compared to FedAvg: ``fed/prox_term/<client>``, the proximal term of each
client's local epoch. Outputs: ``experiments/conv_ae_diffc_fedprox/outputs/<run_id>/``.
"""
from __future__ import annotations

from experiments.conv_ae_diffc_fedavg import (
    build_parser,
    check_args,
    evaluate_clients,
    load_data,
    train_federated,
)
from src.data_loaders.client_scaler import apply_scaler, scaler_tag
from src.data_loaders.clients import split_clients
from src.tracking import start_run

EXPERIMENT = "conv_ae_diffc_fedprox"


def parse_args():
    p = build_parser(__doc__.split("\n")[0])
    p.add_argument("--mu", type=float, default=0.01,
                   help="proximal term weight (0 = FedAvg); try 0.001, 0.01, 0.1")
    a = check_args(p, p.parse_args())
    if a.mu < 0:
        p.error("--mu must be >= 0")
    return a


def run_name(n_clients: int, mu: float, rule: str = "S2") -> str:
    """e.g. ``FedProx mu0.01 diffc_psb SWA time-5`` (``... SWA D1 time-5`` for D1)."""
    return f"FedProx mu{mu:g} diffc_psb SWA {'' if rule == 'S2' else rule + ' '}time-{n_clients}"


def main():
    args = parse_args()
    print("Loading and preprocessing SWaT ...", flush=True)
    d = load_data(args.raw_dir, args.diff_rule)
    n_raw = len(d["features"]) - len(d["diff_scale"])
    print(f"diff rule {args.diff_rule}: {n_raw} sensors + {len(d['diff_scale'])} differences "
          f"= {d['train'].shape[1]} channels", flush=True)
    clients = split_clients(d, n_clients=args.clients)
    clients = apply_scaler(clients, d, args.scaler)
    name = run_name(args.clients, args.mu, args.diff_rule) + scaler_tag(args.scaler)
    config = {"name": name, "model": "ConvAE", "split": "time", "n_clients": args.clients,
              "n_sensors": int(d["train"].shape[1]), "diff_rule": args.diff_rule,
              "diff_channels": [f for f in d["features"] if f.startswith(f"d{d['diff_lag']}_")],
              "rounds": args.rounds,
              "local_epochs": args.local_epochs, "swa_start": args.swa_start,
              "swa": "server, over global weights", "finetune": not args.no_finetune,
              "alarm_rule": "psb, fitted per client", "strategy": "FedProx", "mu": args.mu,
              "scaler": args.scaler, "seed": args.seed, "device": args.device, "data": args.raw_dir}
    with start_run(EXPERIMENT, name, config, args.seed, base_dir=args.out,
                   register=not args.no_register) as run:
        run.logger.info(f"live view: tensorboard --logdir {run.dir / 'tb'} --reload_interval 5")
        model, results = train_federated(clients, args, run, prox_mu=args.mu)
        evaluate_clients(model, clients, args, run, results)


if __name__ == "__main__":
    main()
