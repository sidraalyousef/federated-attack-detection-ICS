"""Per-sensor drift-robust scoring, without dropping sensors (the "psb" rule).

Some SWaT sensors (e.g. the analysers) drift slowly on the attack days. With
one shared score, that drift inflates the typical error of every window, and
an attack on other sensors then adds too little to cross the threshold
("masking"). The psb rule avoids this:

1. **Per-sensor dynamic ratio**: each sensor's reconstruction error is divided
   by *its own* median over the past 24 h (:func:`per_sensor_ratios`), so a
   drifting sensor only raises its own baseline. Past-only: second t never uses
   t or anything after it (Telemanom / DAICS-style dynamic threshold).
2. **Per-sensor bars** (:func:`fit_sensor_bars`): each ratio is divided by how
   high that sensor's ratio normally goes on validation (its 99th percentile),
   raised to ``strength`` (0.25 in our models: 75% shared bar, 25% own bar).
3. **Score** = the largest ratio over sensors (:func:`per_sensor_dynamic_scores`);
   the alarm threshold is the 99th percentile of the same score on validation.

With a threshold, evaluate ``score / threshold`` against 1.0
(:func:`ratio_to_threshold`), so ``evaluate`` / ``evaluate_groups`` work unchanged.
The streaming loop that uses all this is ``src.models.online.stream_scores``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY_S = 24 * 3_600


def rolling_median(values, history=None, window: int = DAY_S,
                   min_periods: int = 600) -> np.ndarray:
    """Past-only rolling median of the last ``window`` rows, per column.

    ``values`` is 1-D (one score per second) or 2-D (seconds x sensors). Row t
    uses rows before t only (``history`` first, then earlier ``values``).
    Rows of ``history`` that are all NaN are dropped; NaNs are ignored in the
    median. Rows with fewer than ``min_periods`` past values are NaN.
    """
    v = np.asarray(values, dtype=float)
    two_d = v.ndim == 2
    v2 = v if two_d else v[:, None]
    if history is None:
        h = np.zeros((0, v2.shape[1]))
    else:
        h = np.asarray(history, dtype=float)
        h = h if h.ndim == 2 else h[:, None]
        h = h[~np.isnan(h).all(axis=1)][-window:]
    frame = pd.DataFrame(np.vstack([h, v2]))
    med = (frame.shift(1).rolling(window, min_periods=min(min_periods, window))
           .median().to_numpy()[len(h):])
    return med if two_d else med[:, 0]


def per_sensor_ratios(errors, history=None, window: int = DAY_S, min_periods: int = 600,
                      bars: np.ndarray | None = None) -> np.ndarray:
    """``error_i / past median of error_i / bar_i``, shape ``(seconds, sensors)``,
    NaN where the median is not defined yet. ``errors`` and ``history`` are
    ``(seconds, sensors)``. ``bars`` is one bar per sensor ``(sensors,)`` or one
    per second and sensor ``(seconds, sensors)`` (transient bars,
    ``src.eval.transient``)."""
    e = np.asarray(errors, dtype=float)
    med = rolling_median(e, history, window, min_periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = e / np.maximum(med, 1e-12)
    ratio[np.isnan(med) | np.isnan(e)] = np.nan
    if bars is not None:
        ratio = ratio / bars
    return ratio


def per_sensor_dynamic_scores(errors, history=None, window: int = DAY_S,
                              min_periods: int = 600,
                              bars: np.ndarray | None = None) -> np.ndarray:
    """Score per second = the largest of :func:`per_sensor_ratios` over sensors.

    Threshold it with ``threshold_from_normal`` on validation scores computed the
    same way (validation compared with its own past). Rows where every ratio is
    NaN stay NaN.
    """
    return max_ratio(per_sensor_ratios(errors, history, window, min_periods, bars))


def max_ratio(ratios) -> np.ndarray:
    """Largest ratio per row (NaN ignored); rows where every ratio is NaN stay NaN."""
    r = np.asarray(ratios, dtype=float)
    nan_rows = np.isnan(r).all(axis=1)
    out = np.where(np.isnan(r), -np.inf, r).max(axis=1).astype(float)
    out[nan_rows] = np.nan
    return out


def top_channel(ratios) -> np.ndarray:
    """Index of the largest ratio per row (the channel that sets the score); -1 if all NaN."""
    r = np.asarray(ratios, dtype=float)
    nan_rows = np.isnan(r).all(axis=1)
    out = np.where(np.isnan(r), -np.inf, r).argmax(axis=1)
    out[nan_rows] = -1
    return out


def fit_sensor_bars(normal_errors, window: int = DAY_S, q: float = 99.0,
                    min_periods: int = 600, strength: float = 1.0) -> np.ndarray:
    """Per-sensor bar: the q-th percentile of each sensor's ratio (error / own
    past median) on normal data, e.g. validation compared with its own past,
    raised to ``strength``.

    ``strength`` blends between one shared bar (0: all bars 1) and fully
    per-sensor bars (1). Validation is calmer than the attack days, so fully
    per-sensor bars are too tight for some sensors; 0.25 was chosen on client C1
    (and again on C1 + C2). Pass the result as ``bars`` to
    :func:`per_sensor_dynamic_scores`."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    e = np.asarray(normal_errors, dtype=float)
    e = e[~np.isnan(e).all(axis=1)]
    med = rolling_median(e, None, window, min_periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = e / np.maximum(med, 1e-12)
    ratio[np.isnan(med)] = np.nan
    bars = np.nanpercentile(ratio, q, axis=0)
    return np.where(np.isfinite(bars) & (bars > 0), bars, 1.0) ** strength


def ratio_to_threshold(scores, thresholds) -> np.ndarray:
    """``scores / thresholds``: evaluate this against a threshold of 1.0.

    NaN where either is NaN.
    """
    s = np.asarray(scores, dtype=float)
    t = np.asarray(thresholds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = s / t
    out[np.isnan(s) | np.isnan(t) | (t <= 0)] = np.nan
    return out
