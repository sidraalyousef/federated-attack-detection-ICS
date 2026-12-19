"""SKAB's Conv-AE (their code, unmodified) on SWaT, as an outside baseline.

The model is SKAB's ``core/Conv_AE.py`` (copied to ``src/models/skab_conv_ae.py``), with SKAB's
pipeline around it, copied from their ``notebooks/Conv_AE.ipynb``:

* ``StandardScaler`` fitted on the training data;
* 60-step windows; Keras fit: up to 100 epochs, batch 32, 10% validation split, early stopping (patience 5);
* window score = sum over sensors of the mean absolute error over the window;
* UCL = 99.9th percentile of the training scores x 4/3;
* a point is an alarm only if the score stays above the UCL for the preceding 60-step stretch.

Data: the project's SWaT preprocessing (``prepare_swat``: 6 h warm-up dropped, 43 sensors, 85/15
train/validation split). Since ``prepare_swat`` min-max scales and SKAB's StandardScaler is applied on top,
the result is the same as StandardScaler on the raw sensors. One deviation: training windows use the
project's stride 10 (36k windows) instead of SKAB's stride 1 (402k), which would take hours on a CPU.

Two variants:
* ``as_is``: SKAB's class exactly. Note its last layer has ONE output channel, so on multivariate data
  Keras broadcasts it against all sensors: the model learns one curve per window (about the mean over
  sensors), not a reconstruction of each sensor. That is how their leaderboard model works on SKAB too.
* ``fixed``: the same network with one output channel per sensor (the only change).

Scored two ways: SKAB's ``chp_score`` on the whole attack file (SKAB alarm rule), and the project's own
metrics (``src.eval``) on the whole attack file and on the held-out clients C2-C5.

    python -m experiments.skab_conv_ae_swat --variant as_is fixed
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loaders.clients import split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import evaluate, threshold_from_normal, window_scores_to_points
from src.eval.federated import pooled_evaluate
from src.eval.skab_metrics import chp_score

OUT = Path("experiments/skab_conv_ae_swat")
Q, UCL_FACTOR = 0.999, 4 / 3
HELD = ["C2", "C3", "C4", "C5"]
COLS = ["raw_f1", "raw_precision", "raw_recall", "pa_f1", "pak_auc_f1", "etapr_f1",
        "auroc", "auprc", "fpr", "n_segments_detected", "n_segments"]


def make_model(variant: str):
    from src.models.skab_conv_ae import Conv_AE

    if variant == "as_is":
        return Conv_AE()

    class FixedConvAE(Conv_AE):
        """SKAB's network with one output channel per sensor (the only change)."""

        def _build_model(self):
            from tensorflow.keras.layers import Conv1D, Conv1DTranspose, Dropout, Input
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.optimizers import Adam

            k = dict(kernel_size=7, padding="same")
            model = Sequential([
                Input(shape=(self.shape[1], self.shape[2])),
                Conv1D(32, strides=2, activation="relu", **k), Dropout(0.2),
                Conv1D(16, strides=2, activation="relu", **k),
                Conv1DTranspose(16, strides=2, activation="relu", **k), Dropout(0.2),
                Conv1DTranspose(32, strides=2, activation="relu", **k),
                Conv1DTranspose(self.shape[2], **k),          # SKAB: filters=1
            ])
            model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
            return model

    return FixedConvAE()


def residuals(model, windows, batch=4096) -> np.ndarray:
    """SKAB's score: sum over sensors of the mean absolute error over the window."""
    out = np.empty(len(windows))
    for s in range(0, len(windows), batch):
        x = np.ascontiguousarray(windows[s:s + batch], dtype=np.float32)
        out[s:s + batch] = np.sum(np.mean(np.abs(x - model.model.predict(x, verbose=0)), axis=1), axis=1)
    return out


def skab_alarm_rule(scores, ucl, n_points):
    """SKAB's rule, copied as-is (same index convention as their notebook)."""
    above = scores > ucl
    # window i is flagged at index i if windows i-59 .. i-1 are all above (their loop, vectorised)
    run = np.convolve(above.astype(int), np.ones(WINDOW - 1, int), mode="full")[:len(above)]
    idx = np.arange(WINDOW - 1, len(scores) - WINDOW + 1)
    ok = run[idx - 1] == WINDOW - 1
    pred = np.zeros(n_points, int)
    pred[idx[ok]] = 1
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", default="data/raw/swat")
    p.add_argument("--variant", nargs="+", default=["as_is", "fixed"], choices=["as_is", "fixed"])
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    d = prepare_swat(a.raw)
    sc = StandardScaler().fit(d["train"])
    std = {k: sc.transform(d[k]).astype(np.float32) for k in ("train", "val", "attack")}
    y = d["attack_labels"].astype(int)
    clients = split_clients({**d, **std}, n_clients=5)
    print(f"SWaT: {len(d['features'])} sensors, train {len(std['train'])} s, attack {len(y)} s", flush=True)

    rows = []
    for variant in a.variant:
        t0 = time.time()
        model = make_model(variant)
        model.fit(np.ascontiguousarray(make_windows(std["train"], WINDOW, TRAIN_STRIDE)))
        epochs = len(model.model.history.history["loss"])
        tr = residuals(model, make_windows(std["train"], WINDOW, TRAIN_STRIDE))
        va = residuals(model, make_windows(std["val"], WINDOW, EVAL_STRIDE))
        ucl = np.quantile(tr, Q) * UCL_FACTOR
        q99 = threshold_from_normal(va)                       # project rule: q99 on validation
        print(f"[{variant}] trained {epochs} epochs in {time.time() - t0:.0f} s", flush=True)

        # whole attack file
        att = residuals(model, make_windows(std["attack"], WINDOW, EVAL_STRIDE))
        pts = window_scores_to_points(att, len(y), WINDOW)
        idx = pd.date_range("2015-12-28", periods=len(y), freq="s")
        pred = skab_alarm_rule(att, ucl, len(y))
        f1, far, mar = chp_score([pd.Series(y, index=idx)], [pd.Series(pred, index=idx)],
                                 metric="binary", verbose=False)
        rows.append({"variant": variant, "data": "attack file", "scoring": "SKAB chp_score (alarm rule)",
                     "raw_f1": f1, "fpr": far / 100, "raw_recall": 1 - mar / 100})
        pred_pts = np.where(np.isnan(pts), np.nan, pred.astype(float))
        for name, s, t in [("alarm rule (0/1)", pred_pts, 0.5), ("scores @ SKAB UCL", pts, ucl),
                           ("scores @ q99 validation", pts, q99)]:
            r = evaluate(s, y, t)
            rows.append({"variant": variant, "data": "attack file", "scoring": name, **{c: r[c] for c in COLS}})

        # held-out clients C2-C5, windows cut inside each client
        cs = [c for c in clients if c["name"] in HELD]
        s_c, y_c, g_c, p_c = [], [], [], []
        for c in cs:
            ws = residuals(model, make_windows(c["attack"], WINDOW, EVAL_STRIDE))
            n = len(c["attack"])
            s_c.append(window_scores_to_points(ws, n, WINDOW))
            p_c.append(np.where(np.isnan(s_c[-1]), np.nan, skab_alarm_rule(ws, ucl, n).astype(float)))
            y_c.append(c["attack_labels"].astype(int))
            g_c.append(np.full(n, c["name"]))
        S, P, Y, G = (np.concatenate(v) for v in (s_c, p_c, y_c, g_c))
        for name, s, t in [("alarm rule (0/1)", P, 0.5), ("scores @ SKAB UCL", S, ucl),
                           ("scores @ q99 validation", S, q99)]:
            r = pooled_evaluate(s, Y, G, t)
            rows.append({"variant": variant, "data": "C2-C5", "scoring": name, **{c: r[c] for c in COLS}})

        json.dump({"variant": variant, "epochs": epochs, "ucl": float(ucl), "q99_val": float(q99),
                   "train_seconds": round(time.time() - t0)}, open(a.out / f"run_{variant}.json", "w"))
        pd.DataFrame(rows).to_csv(a.out / "results.csv", index=False)

    tab = pd.DataFrame(rows)
    tab.to_csv(a.out / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
