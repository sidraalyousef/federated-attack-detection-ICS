"""First-difference (rate-of-change) channels for diffc_psb.

Kravchik & Shabtai (2018) add ``x(t) - x(t - lag)`` as extra inputs. Many SWaT
attacks change how fast a tank fills or drains while the level itself stays in
its normal range, so only a rate-of-change channel sees them.

Which sensors get a difference is decided by ``channel_kinds`` (a rule fixed
before any result): continuous levels and flows (LIT, FIT) only. All raw
sensors are always kept. The shared preprocessing is not changed: the
differences are added to a copy of the ``prepare_swat`` dict.

    d = prepare_swat(raw_dir)
    d = add_differences(d, LAG, only=diff_channels(d["features"], DIFF_SETS["S2"]))
    # d["train"] etc. now have 43 + 12 = 55 columns
"""
from __future__ import annotations

import numpy as np

LAG = 10   # seconds; chosen on client C1 from {1, 10}


def differences(x: np.ndarray, lag: int) -> np.ndarray:
    """``D(t) = x(t) - x(t - lag)`` inside one contiguous file; the first
    ``lag`` rows are 0. Past-only."""
    if lag < 1:
        raise ValueError("lag must be >= 1")
    x = np.asarray(x, dtype=np.float64)
    d = np.zeros_like(x)
    d[lag:] = x[lag:] - x[:-lag]
    return d


def add_differences(d: dict, lag: int = LAG, only=None) -> dict:
    """Copy of a ``prepare_swat`` dict with ``[X, D]`` in train / val / attack.

    D is computed separately inside each file (train, val, attack) and scaled
    per channel by its max absolute value on the training split only (a zero
    max becomes 1), so it lies in about [-1, 1]. Nothing is clipped.

    ``only`` (optional, default all): feature names that get a difference
    channel; every raw feature is always kept. D's columns follow the order of
    ``d["features"]`` and are named ``d<lag>_<feature>``.

    Federated note: the scale comes from the training data. In a federated
    setting the clients must agree on it (e.g. share only each channel's
    largest absolute change), like the min-max scaling of the raw sensors.
    """
    feats = list(d["features"])
    if only is None:
        cols = np.arange(len(feats))
    else:
        missing = set(only) - set(feats)
        if missing:
            raise ValueError(f"unknown features in only: {sorted(missing)}")
        cols = np.array([i for i, f in enumerate(feats) if f in set(only)], dtype=int)
    diffs = {k: differences(np.asarray(d[k])[:, cols], lag) for k in ("train", "val", "attack")}
    scale = np.abs(diffs["train"]).max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    out = dict(d)
    for k, dk in diffs.items():
        out[k] = np.hstack([d[k], (dk / scale).astype(np.float32)]).astype(np.float32)
    out["features"] = feats + [f"d{lag}_{feats[i]}" for i in cols]
    out["diff_scale"] = scale
    out["diff_lag"] = lag
    return out
