"""Tune the centralized LSTM-AE on SWaT: model size, training length and denoising.

Each variant trains an ``LSTMAE`` from scratch (same seed) on all 43 sensors and is then
scored with the drift-robust pipeline from ``experiments/conv_ae_adaptive.py``:

``fixed``         window MSE, fixed threshold = 99th percentile of validation (the old rule).
``psb_dynamic``   per-sensor errors divided by each sensor's own past-24 h median, largest
                  ratio, one fixed bar per sensor (``--bar-strength``); no weight updates.
``psb_online``    ``psb_dynamic`` + label-free fine-tuning every 6 h (``--online``; slow).

Variants (what they change, and why for an LSTM):

``base``            hidden 64, latent 16, 1 layer: the model of ``lstm_ae_centralized``.
``long``            same model, twice as many epochs. The validation loss was still
                    falling at epoch 20, so the model may simply be under-trained.
``wide``            hidden 128, latent 32: more capacity in the recurrent state and a
                    wider bottleneck.
``deep``            2 stacked LSTM layers with dropout 0.1 between them (the only place
                    ``nn.LSTM`` applies dropout).

Three denoising variants were also run (``noise_0.05``, ``sensormask_0.1`` and
``wide_noise``: Gaussian input noise and sensor masking). They used the noise options of
``train_ae`` that were later removed from ``src/models/conv_ae.py`` because they did not
help either model, so they are no longer in ``VARIANTS``. Their results stay in
``experiments/lstm_ae_tuning/RESULTS.md`` (run on ``main`` at ``4e6195c``).
The models we keep are in ``experiments/lstm_ae_winners.py``.

How to read the results (important). The reconstruction loss on the normal validation days
(``val_loss``) is the only number that may be used to choose a variant: it needs no attack
labels. The test columns (F1, attacks detected, ...) are reported for every variant as a
sensitivity table, not for picking the best one. Choosing the variant with the best test
score would make the final number optimistic. A lower ``val_loss`` is not guaranteed to
detect more attacks (a model that reconstructs everything well also reconstructs attacks),
so check the pattern across variants rather than the last digit.

Run from the repo root (each variant takes 15 to 40 min on a laptop CPU):

    python -m experiments.lstm_ae_tuning --variants base long
    python -m experiments.lstm_ae_tuning --variants base --epochs 2     # quick check
    python -m experiments.lstm_ae_tuning --variants wide --online       # + psb_online

Results are appended to ``experiments/lstm_ae_tuning/outputs/results.csv`` after every
variant (a stopped run keeps what it finished); weights go to ``<variant>/lstm_ae.pt``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loaders.clients import client_windows, points_from_clients, split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import evaluate_groups, threshold_from_normal
from src.eval.adaptive import ratio_to_threshold
from src.eval.federated import client_table, pooled_evaluate
from src.models import LSTMAE, score_windows, sensor_errors, train_ae
from src.models.online import stream_scores

OUT_DIR = Path("experiments/lstm_ae_tuning/outputs")

# name -> (LSTMAE kwargs, train_ae kwargs, epochs)
VARIANTS: dict[str, tuple[dict, dict, int]] = {
    "base": ({}, {}, 30),
    "long": ({}, {}, 60),
    "wide": ({"hidden": 128, "latent": 32}, {}, 30),
    "deep": ({"num_layers": 2, "dropout": 0.1}, {}, 30),
}
PIPELINES = ("fixed", "psb_dynamic", "psb_online")


def to_points(window_values: np.ndarray, n_points: int) -> np.ndarray:
    """Window values (stride 1) -> per second, each window's value on its last second.

    Works for 1-D scores and 2-D per-sensor errors; the first WINDOW-1 rows are NaN.
    """
    out = np.full((n_points,) + window_values.shape[1:], np.nan)
    out[WINDOW - 1:] = window_values
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--pipelines", nargs="+", default=["fixed", "psb_dynamic"], choices=PIPELINES)
    p.add_argument("--online", action="store_true", help="also run psb_online (slow)")
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--n-clients", type=int, default=5, choices=(3, 5))
    p.add_argument("--epochs", type=int, default=None, help="override every variant's epochs")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--bar-strength", type=float, default=0.25)
    p.add_argument("--q", type=float, default=99.0, help="validation percentile for all thresholds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--retrain", action="store_true", help="ignore saved weights")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    return p.parse_args()


def build_and_train(name, d, train_w, val_w, args):
    """Train (or load) the variant; returns ``(model, history, seconds_spent_training)``."""
    model_kw, reg_kw, epochs = VARIANTS[name]
    epochs = args.epochs or epochs
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "lstm_ae.pt"
    torch.manual_seed(args.seed)
    model = LSTMAE(n_features=d["train"].shape[1], window=WINDOW, **model_kw)
    if weights.exists() and not args.retrain and (folder / "history.csv").exists():
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        print(f"loaded {weights}", flush=True)
        return model, pd.read_csv(folder / "history.csv").to_dict("records"), 0.0
    t0 = time.perf_counter()
    history = train_ae(model, train_w, epochs=epochs, batch_size=args.batch_size, lr=args.lr,
                       val_windows=val_w[::10], device=args.device, seed=args.seed,
                       verbose=False, **reg_kw)
    torch.save(model.state_dict(), weights)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    return model, history, time.perf_counter() - t0


def evaluate_pipeline(pipeline, model, d, clients, train_w, val_err, reg_kw, args):
    """Pooled and per-client evaluation of one scoring rule on the time-based clients."""
    val_mse = val_err.mean(axis=1)
    if pipeline == "fixed":
        windows = [score_windows(model, client_windows(c)["attack"], device=args.device)
                   for c in clients]
        scores, labels, groups = points_from_clients(windows, clients)
        threshold = threshold_from_normal(val_mse, q=args.q)
    else:
        out = stream_scores(model, [c["attack"] for c in clients], val_err,
                            bar_strength=args.bar_strength, train_windows=train_w,
                            finetune=pipeline == "psb_online", q=args.q,
                            seed=args.seed, device=args.device, verbose=False)
        ratios = [ratio_to_threshold(s, t) for s, t in zip(out["scores"], out["thresholds"])]
        scores, labels, groups = points_from_clients(ratios, clients)
        threshold = 1.0
    per_client = client_table(evaluate_groups(scores, labels, groups, threshold))
    return pooled_evaluate(scores, labels, groups, threshold), per_client, (scores, labels, groups)


def run_variant(name, d, clients, args):
    import copy

    _, reg_kw, _ = VARIANTS[name]
    train_w = make_windows(d["train"])
    val_w = make_windows(d["val"], stride=EVAL_STRIDE)
    model, history, train_s = build_and_train(name, d, train_w, val_w, args)
    n_params = sum(p.numel() for p in model.parameters())
    val_err = to_points(sensor_errors(model, val_w, device=args.device), len(d["val"]))

    pipelines = list(args.pipelines) + (["psb_online"] if args.online and "psb_online" not in args.pipelines else [])
    rows = []
    for pipeline in pipelines:
        t0 = time.perf_counter()
        # psb_online updates the weights: give it a copy so the saved model stays as trained.
        m = copy.deepcopy(model) if pipeline == "psb_online" else model
        r, per_client, saved = evaluate_pipeline(pipeline, m, d, clients, train_w, val_err, reg_kw, args)
        folder = args.out / name
        per_client.to_csv(folder / f"per_client_{pipeline}.csv")
        np.savez_compressed(folder / f"scores_{pipeline}.npz", scores=saved[0], labels=saved[1], groups=saved[2])
        rows.append({
            "variant": name, "pipeline": pipeline, "params": n_params,
            "epochs": len(history), "train_loss": history[-1]["train_loss"],
            "val_loss": history[-1].get("val_loss", np.nan),
            "precision": r["raw_precision"], "recall": r["raw_recall"], "raw_f1": r["raw_f1"],
            "pak_auc_f1": r["pak_auc_f1"], "etapr_f1": r["etapr_f1"], "auroc": r["auroc"],
            "fpr": r["fpr"], "max_client_fpr": float(per_client["fpr"].max()),
            "attacks": f"{r['n_segments_detected']}/{r['n_segments']}",
            "train_min": round(train_s / 60, 1), "eval_min": round((time.perf_counter() - t0) / 60, 1),
        })
    return rows


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    print("Loading and preprocessing SWaT (all 43 sensors) ...", flush=True)
    d = prepare_swat(args.raw_dir)
    clients = split_clients(d, n_clients=args.n_clients)
    results_path = args.out / "results.csv"
    for name in args.variants:
        print(f"\n=== {name} ===", flush=True)
        for row in run_variant(name, d, clients, args):
            print(f"{name:15s} {row['pipeline']:12s} val_loss {row['val_loss']:.5f}  "
                  f"precision {row['precision']:.3f}  recall {row['recall']:.3f}  "
                  f"raw F1 {row['raw_f1']:.3f}  eTaPR {row['etapr_f1']:.3f}  "
                  f"FPR {row['fpr']:.3f}  attacks {row['attacks']}", flush=True)
            pd.DataFrame([row]).to_csv(results_path, mode="a", index=False,
                                       header=not results_path.exists())
    res = (pd.read_csv(results_path).drop_duplicates(["variant", "pipeline"], keep="last")
           .set_index(["variant", "pipeline"]))
    with pd.option_context("display.width", 240, "display.max_columns", 30,
                           "display.float_format", "{:.4f}".format):
        print("\nAll results:\n", res)
    (args.out / "config.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, indent=2))


if __name__ == "__main__":
    main()
