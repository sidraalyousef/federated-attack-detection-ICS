"""Automatic, name-free version of S2 ("Option A"): which channels get a difference channel.

RULE, written down on 19 Dec 2026 before computing it on any dataset (normal data only):

1. Start from D1: every raw channel with more than 5 distinct values in the training data.
2. Drop the channels that drift: two-sample Kolmogorov-Smirnov statistic between the training
   and validation parts of the normal data (100,000 random rows of each, seed 0) above 0.5.
   This is the same test and threshold already used in ``experiments/conv_ae_wadi.py``
   (``--drift-ks 0.5``), where it was fixed from a gap in the K-S values of WADI's normal data.
3. The channels left get a lag-10 difference channel ("A rule"). All raw channels stay inputs.

Why: on SWaT, the channels D1 adds over S2 (levels and flows) are mostly analysers, which
drift and double the false alarms. Expected weak spot: pressures do not drift much and will
probably stay in.

Honest caveat: written after seeing which channels S2 picks on SWaT and after WADI results,
so it is not independent of either.

    python experiments/diff_rule_auto.py data/processed/swat_scaled.npz data/processed/wadi_scaled.npz
"""
from __future__ import annotations

import re
import sys

import numpy as np

KS_MAX, N_ROWS, MIN_DISTINCT = 0.5, 100_000, 5


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample K-S statistic (numpy only)."""
    a, b = np.sort(a), np.sort(b)
    v = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, v, side="right") / len(a)
                               - np.searchsorted(b, v, side="right") / len(b))))


def a_rule(train: np.ndarray, val: np.ndarray, features) -> tuple[list[str], dict]:
    feats = [str(f) for f in features]
    rng = np.random.default_rng(0)
    it = rng.choice(len(train), min(N_ROWS, len(train)), replace=False)
    iv = rng.choice(len(val), min(N_ROWS, len(val)), replace=False)
    ks, keep = {}, []
    for i, f in enumerate(feats):
        if f.startswith("d10_") or len(np.unique(train[:, i])) <= MIN_DISTINCT:
            continue
        ks[f] = ks_stat(train[it, i], val[iv, i])
        if ks[f] <= KS_MAX:
            keep.append(f)
    return keep, ks


def main():
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        keep, ks = a_rule(z["train"], z["val"], z["features"])
        dropped = sorted((f for f in ks if f not in keep), key=lambda f: -ks[f])
        print(f"\n{path}: D1 has {len(ks)} channels; A rule keeps {len(keep)}, drops {len(dropped)} (K-S > {KS_MAX})")
        print("  kept:   ", ", ".join(f"{f}({ks[f]:.2f})" for f in keep))
        print("  dropped:", ", ".join(f"{f}({ks[f]:.2f})" for f in dropped))
        if "swat" in path.lower():
            s2 = [f for f in ks if re.match(r"^(LIT|FIT)\d+$", f)]
            print(f"  S2 (LIT/FIT by name, {len(s2)}): {', '.join(s2)}")
            print(f"  in A not S2: {[f for f in keep if f not in s2]}; in S2 not A: {[f for f in s2 if f not in keep]}")


if __name__ == "__main__":
    main()
