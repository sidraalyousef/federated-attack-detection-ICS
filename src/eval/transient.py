"""Transient bars: a second, looser bar per channel, used only right after a linked switch.

After an actuator switches (a pump starts, a valve opens), some sensors misbehave
for a short while in a normal way (the SWaT UF backwash is one example). The
psb rule (``src.eval.adaptive``) gives each channel one bar. Here each channel
gets two, both learned from **validation normal data only** (no labels, no tag
names):

1. **Links** (:func:`learn_links`). With ``r_s(t)`` = channel s's error / its own
   past-24 h median (the psb ratio before the bar), ``lift(a, s)`` = q90 of r_s
   over the seconds within ``H`` after a switch of discrete channel a, divided
   by q90 of r_s over all seconds. ``a -> s`` is a link if lift >= ``LIFT`` and a
   switched at least ``MIN_EVENTS`` times in validation.
2. **Mask** (:func:`transient_mask`): channel s is "transient" at second t if a
   linked actuator switched in ``(t - window - H, t]`` (the window ending at t
   plus H seconds before it).
3. **Bars** (:func:`fit_transient_bars`): ``bar_steady`` = q99 of r_s over
   non-transient validation seconds, ``bar_trans`` = q99 over transient ones,
   both ``** strength``; ``bar_trans >= bar_steady`` (clamped: transient
   periods are only ever looser). A channel with no links or fewer than
   ``MIN_SECONDS`` transient validation seconds keeps its plain psb bar for both.

No gate: nothing is set to zero and no window is skipped; only the divisor
changes. Switch events are read from the raw stream itself (past-only).

Constants fixed before any result: H = 120 s, lift 1.5, >= 5 events, >= 300 s.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .adaptive import DAY_S, rolling_median

H = 120
LIFT = 1.5
MIN_EVENTS = 5
MIN_SECONDS = 300
LIFT_Q = 90.0


def normal_ratios(normal_errors, window: int = DAY_S, min_periods: int = 600) -> np.ndarray:
    """``error / own past median`` on normal data compared with its own past, exactly
    as ``fit_sensor_bars`` computes it (all-NaN rows must already be removed)."""
    e = np.asarray(normal_errors, dtype=float)
    med = rolling_median(e, None, window, min_periods)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = e / np.maximum(med, 1e-12)
    ratio[np.isnan(med)] = np.nan
    return ratio


def after_events(events, n_seconds: int, span: int) -> np.ndarray:
    """Boolean per second: some event e with ``t - span < e <= t``. Events may be
    negative (switches before this series started) or past the end."""
    diff = np.zeros(n_seconds + 1, dtype=np.int64)
    for e in np.asarray(events, dtype=np.int64):
        lo, hi = max(int(e), 0), min(int(e) + span, n_seconds)
        if lo < hi:
            diff[lo] += 1
            diff[hi] -= 1
    return np.cumsum(diff[:-1]) > 0


def lift_table(val_ratios, val_events: Mapping[str, np.ndarray], h: int = H,
               q: float = LIFT_Q) -> pd.DataFrame:
    """``lift(a, s)`` for every discrete channel a (rows) and model channel s (columns)."""
    r = np.asarray(val_ratios, dtype=float)
    overall = np.nanpercentile(r, q, axis=0)
    rows = {}
    for a, ev in val_events.items():
        m = after_events(ev, len(r), h)
        if m.sum() == 0:
            rows[a] = np.full(r.shape[1], np.nan)
            continue
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            after = np.nanpercentile(r[m], q, axis=0)
            rows[a] = after / overall
    return pd.DataFrame.from_dict(rows, orient="index")


def learn_links(val_ratios, val_events: Mapping[str, np.ndarray], h: int = H,
                lift: float = LIFT, min_events: int = MIN_EVENTS
                ) -> tuple[dict[str, dict[int, float]], pd.DataFrame]:
    """Links ``{actuator: {channel index: lift}}`` and the full lift table."""
    tab = lift_table(val_ratios, val_events, h)
    links = {}
    for a, ev in val_events.items():
        if len(ev) < min_events:
            continue
        row = tab.loc[a].to_numpy(dtype=float)
        hit = np.flatnonzero(np.nan_to_num(row, nan=0.0) >= lift)
        if hit.size:
            links[a] = {int(s): float(row[s]) for s in hit}
    return links, tab


def transient_mask(events: Mapping[str, np.ndarray], links: Mapping[str, Mapping[int, float]],
                   n_seconds: int, n_channels: int, window: int, h: int = H) -> np.ndarray:
    """``(n_seconds, n_channels)`` booleans: channel s is transient at second t if a
    linked actuator switched in ``(t - window - h, t]``."""
    mask = np.zeros((n_seconds, n_channels), dtype=bool)
    for a, chans in links.items():
        if not chans or a not in events:
            continue
        m = after_events(events[a], n_seconds, window + h)
        if m.any():
            mask[np.ix_(m, list(chans))] = True
    return mask


def fit_transient_bars(val_ratios, mask, strength: float, min_seconds: int = MIN_SECONDS,
                       q: float = 99.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(bar_steady, bar_trans, used)`` per channel.

    ``used[s]`` is False for the fallback (no transient validation second, or
    fewer than ``min_seconds``): then both bars are the plain psb bar (q99 over
    all validation seconds), so the channel scores exactly as in psb.
    """
    r = np.asarray(val_ratios, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    def bar(x):
        b = np.nanpercentile(x, q) if np.isfinite(x).any() else np.nan
        return (b if np.isfinite(b) and b > 0 else 1.0) ** strength

    n = r.shape[1]
    steady, trans, used = np.empty(n), np.empty(n), np.zeros(n, dtype=bool)
    for s in range(n):
        valid = ~np.isnan(r[:, s])
        n_t = int((mask[:, s] & valid).sum())
        if n_t < min_seconds:
            steady[s] = trans[s] = bar(r[:, s])
            continue
        used[s] = True
        steady[s] = bar(r[~mask[:, s], s])
        trans[s] = max(bar(r[mask[:, s], s]), steady[s])
    return steady, trans, used


def bars_per_second(mask, steady, trans) -> np.ndarray:
    """``bars[t, s] = trans[s] if mask[t, s] else steady[s]``."""
    return np.where(np.asarray(mask, dtype=bool), np.asarray(trans)[None, :],
                    np.asarray(steady)[None, :])


def series_events(events_full: Mapping[str, np.ndarray], start: int, end: int,
                  lookback: int) -> dict[str, np.ndarray]:
    """Events of rows ``[start, end)`` of a longer stream, in that slice's own
    seconds; switches up to ``lookback`` s before ``start`` are kept (negative)."""
    out = {}
    for a, ev in events_full.items():
        ev = np.asarray(ev, dtype=np.int64)
        keep = (ev > start - lookback) & (ev < end)
        out[a] = ev[keep] - start
    return out


def window_mask(mask_seconds: np.ndarray, window: int) -> np.ndarray:
    """Per-second mask -> per-window mask (window i ends at second i + window - 1)."""
    return mask_seconds[window - 1:]


def fit(val_points, val_events, *, strength: float, window: int,
        threshold_window: int = DAY_S, q: float = 99.0, h: int = H, lift: float = LIFT,
        min_events: int = MIN_EVENTS, min_seconds: int = MIN_SECONDS) -> dict:
    """Everything learned on validation. ``val_points`` is ``(seconds, channels)`` with
    NaN warm-up rows (they are dropped here, after the events are placed)."""
    v = np.asarray(val_points, dtype=float)
    keep = ~np.isnan(v).all(axis=1)
    r = normal_ratios(v[keep], threshold_window)
    # only leading warm-up rows may be NaN: shift events onto the kept rows
    # (switches during the warm-up become negative and still count)
    first = int(np.argmax(keep))
    if not keep[first:].all():
        raise ValueError("val_points may only have NaN rows at the start")
    ev_kept = {a: np.asarray(e, dtype=np.int64) - first for a, e in val_events.items()}
    links, tab = learn_links(r, ev_kept, h, lift, min_events)
    mask = transient_mask(ev_kept, links, len(r), r.shape[1], window, h)
    steady, trans, used = fit_transient_bars(r, mask, strength, min_seconds, q)
    return {"links": links, "lift": tab, "val_mask": mask, "bar_steady": steady,
            "bar_trans": trans, "used": used, "val_ratios_shape": r.shape,
            "n_val_events": {a: int(len(e)) for a, e in ev_kept.items()}, "h": h}


def describe_links(links, names: Sequence[str]) -> pd.DataFrame:
    rows = [{"actuator": a, "channel": names[s], "lift": l}
            for a, ch in links.items() for s, l in sorted(ch.items(), key=lambda x: -x[1])]
    return pd.DataFrame(rows, columns=["actuator", "channel", "lift"])
