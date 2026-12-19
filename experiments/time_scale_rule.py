"""Choose the time step k (seconds per step) for a plant from its NORMAL training data only.

Idea: a plant whose signals change slowly gets a longer step (so a 60-step window covers more
time), a plant that changes fast keeps 1 s. No labels and no attack data are read.

RULE, written down on 19 Dec 2026 before computing it on any dataset:

1. Channels: raw channels with more than 5 distinct values in the training data (the D1 test:
   continuous signals; actuators, setpoints and constants are left out). Difference channels
   are not used.
2. For each channel: its range r = 99th - 1st percentile of the training data. For lags
   L in {1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200} s, d(L) = median |x(t + L) - x(t)|.
   Its time scale tau = the smallest L with d(L) >= 0.05 * r ("time to move 5% of its range");
   if no lag reaches it, tau = 1200 s.
3. Plant time scale T = median of tau over the channels.
4. k = the largest value in {1, 2, 5, 10, 20} with k <= T / 10 (at least 10 steps per
   meaningful change), and k = 1 if none qualifies.

Honest caveat for the report: the two constants (5% of range, 10 steps) were set before the
numbers were computed, but after WADI results at 1 s and 10 s had been seen, so the rule is
not independent of WADI.

    python experiments/time_scale_rule.py data/processed/swat_scaled.npz data/processed/wadi_scaled.npz
"""
from __future__ import annotations

import sys

import numpy as np

LAGS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200)
FRAC, STEPS_PER_CHANGE = 0.05, 10
K_CHOICES = (1, 2, 5, 10, 20)


def channel_tau(x: np.ndarray) -> int:
    r = np.percentile(x, 99) - np.percentile(x, 1)
    if r <= 0:
        return LAGS[-1]
    for lag in LAGS:
        if lag >= len(x):
            break
        if np.median(np.abs(x[lag:] - x[:-lag])) >= FRAC * r:
            return lag
    return LAGS[-1]


def plant_scale(train: np.ndarray, features) -> tuple[float, int, dict]:
    taus = {}
    for i, f in enumerate(features):
        f = str(f)
        if f.startswith("d10_"):
            continue
        col = train[:, i]
        if len(np.unique(col)) <= 5:
            continue
        taus[f] = channel_tau(col.astype(np.float64))
    T = float(np.median(list(taus.values())))
    k = max([c for c in K_CHOICES if c <= T / STEPS_PER_CHANGE], default=1)
    return T, k, taus


def main():
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        T, k, taus = plant_scale(z["train"], z["features"])
        counts = {lag: sum(v == lag for v in taus.values()) for lag in LAGS}
        print(f"\n{path}: {len(taus)} continuous channels, plant time scale T = {T:g} s -> k = {k}")
        print("  channels per tau:", {lag: n for lag, n in counts.items() if n})
        print("  per channel:", ", ".join(f"{f}:{t}" for f, t in sorted(taus.items(), key=lambda kv: kv[1])))


if __name__ == "__main__":
    main()
