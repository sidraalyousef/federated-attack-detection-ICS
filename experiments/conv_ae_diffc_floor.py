"""Median floor for the psb alarm rule, chosen on SWaT C1 (development client) only.

Why: on HAI, channels that are almost always flat (differences of setpoints) have a median
error near 0, so error / median explodes when they move and sets the alarm threshold for the
whole plant (``experiments/conv_ae_diffc_hai_top_channel/NOTES.md``).

Change tested: ``error / max(own 24 h median, floor)`` with

    floor = c * (median over channels of each channel's median validation error)

so the floor is relative to the plant's own normal data (no labels, no tag names).

FIXED BEFORE ANY RESULT
* Model: diffc_D1 + SWA (the HAI recipe), saved weights, seeds 0-4, online fine-tuning as is.
* Grid: c in {0 (current rule), 0.01, 0.03, 0.1, 0.3, 1}. Nothing else changes.
* Data: the C1 part of the stream only. C2-C5 is not scored or printed.
* A value passes if, on the mean over seeds, F1 >= base - 0.01, FPR <= base + 0.2 pp and
  attacks >= base - 1 (the rule already used in ``RESULTS_generic.md``).
* Pick the LARGEST c that passes: the most protection that costs nothing on C1.
  If none passes, keep the current rule.

    python -m experiments.conv_ae_diffc_floor --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_winners import data_for, metrics
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval import adaptive
from src.eval.adaptive import ratio_to_threshold
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_diffc_floor")
WEIGHTS = Path("experiments/conv_ae_winners/outputs/final/weights")
GRID = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
_plain_median = adaptive.rolling_median


class median_floor:
    """Within the block, every rolling median of ``src.eval.adaptive`` is at least ``floor``
    (bars, threshold and test scores alike). NaN medians stay NaN. Shared code is unchanged."""

    def __init__(self, floor: float):
        self.floor = float(floor)

    def __enter__(self):
        adaptive.rolling_median = lambda *a, **k: np.maximum(_plain_median(*a, **k), self.floor)

    def __exit__(self, *exc):
        adaptive.rolling_median = _plain_median


def plant_floor(val_err, c: float) -> float:
    """``c`` times the typical (median) channel's median validation error."""
    e = np.asarray(val_err, dtype=float)
    return c * float(np.median(np.nanmedian(e, axis=0)))


def decide(runs: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    m = runs.groupby("c")[["raw_f1", "precision", "recall", "fpr", "auprc", "auroc", "etapr_f1", "attacks",
                           "attacks_late", "false_events_per_day", "factor"]].mean()
    b = m.loc[0.0]
    m["pass"] = ((m.raw_f1 >= b.raw_f1 - 0.01) & (m.fpr <= b.fpr + 0.002) & (m.attacks >= b.attacks - 1))
    return m, float(m.index[m["pass"]].max())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--grid", type=float, nargs="+", default=list(GRID))
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "runs_C1.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    d = data_for("diffc", prepare_swat(a.raw_dir), rule="D1")
    c1 = split_clients(d, n_clients=5)[0]
    train_w, n = make_windows(d["train"]), d["train"].shape[1]
    val_w = make_windows(d["val"], stride=EVAL_STRIDE)
    feats = np.array(d["features"])
    print(f"{n} channels, C1 {len(c1['attack'])} s", flush=True)
    for seed in a.seeds:
        state = torch.load(a.weights_dir / f"diffc_D1_seed{seed}.pt", map_location="cpu")
        val_err = None
        for c in a.grid:
            if any(r["seed"] == seed and r["c"] == c for r in rows):
                continue
            net = ConvAE(n_features=n, window=WINDOW)
            net.load_state_dict(state)
            if val_err is None:
                val_err = np.full((len(d["val"]), n), np.nan)
                val_err[WINDOW - 1:] = sensor_errors(net, val_w, device="cpu")
            floor = plant_floor(val_err, c)
            with median_floor(floor):
                out = stream_scores(net, [c1["attack"]], val_err, train_windows=train_w, seed=seed,
                                    device="cpu", verbose=False, return_top=True)
            s, y, g = points_from_clients(
                [ratio_to_threshold(out["scores"][0], out["thresholds"][0])], [c1])
            hot = out["scores"][0] > out["factor"]
            top = pd.Series(feats[out["top"][0][hot]]).value_counts().head(3)
            rows.append({"c": c, "seed": seed, "floor": floor, "factor": out["factor"],
                         "channels_floored": int((np.nanmedian(val_err, axis=0) < floor).sum()),
                         "top_alarm_channels": " ".join(f"{k}:{v}" for k, v in top.items()),
                         **metrics(s, y, g, ["C1"])})
            pd.DataFrame(rows).to_csv(path, index=False)
            r = rows[-1]
            print(f"seed {seed} c {c:<5} floor {floor:.2e} ({r['channels_floored']} ch) factor {r['factor']:.1f} "
                  f"F1 {r['raw_f1']:.3f} FPR {r['fpr']:.2%} attacks {r['attacks']}/{r['n_attacks']}", flush=True)
    m, best = decide(pd.DataFrame(rows))
    m.to_csv(a.out / "summary_C1.csv")
    print(m.round(4).to_string(), f"\npicked c = {best}", flush=True)


if __name__ == "__main__":
    main()
