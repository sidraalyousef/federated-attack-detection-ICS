"""Kind of each channel, inferred from normal training data only (no tag names, no labels).

The rules below were fixed before any result was seen, so they can be used on
any plant (SWaT, HAI, WADI) without reading tag names:

==============  ==============================================================
``constant``    std == 0 on train (or a single distinct value)
``discrete``    2-5 distinct values on train (actuator-like: valves, pumps)
``continuous``  more than 5 distinct values
==============  ==============================================================

Distinct values are counted on the (min-max scaled) data after rounding to 6
decimals, so float noise does not add fake values. Min-max scaling keeps the
count, so scaled and raw data give the same kinds.

Two other helpers:

* :func:`responsiveness`: ``std(x[t] - x[t - lag]) / std(x)`` for continuous
  channels. Fast-moving signals (flows, levels) are high; slow drifters (e.g.
  analysers) are low.
* :func:`switch_events`: the seconds where a discrete channel changes value
  (used by the transient bars, ``src.eval.transient``).

Difference-channel rules (which channels get an extra lag-10 difference,
``src.data_loaders.differences``), fixed before any result:

* ``D1``: every continuous channel;
* ``D2``: continuous channels with responsiveness >= ``RESP_MIN`` (0.05).

The old name-based rule (``S2``, levels and flows) stays in ``channel_kinds``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCRETE_MAX = 5      # at most this many distinct values -> discrete
DECIMALS = 6          # rounding before counting distinct values
RESP_LAG = 10         # seconds, same lag as the difference channels
RESP_MIN = 0.05       # D2: continuous channels at least this responsive
DIFF_RULES = ("D1", "D2")


def frame(d: dict, split: str = "train") -> pd.DataFrame:
    """One split of a ``prepare_swat``-style dict as a DataFrame with feature names."""
    return pd.DataFrame(np.asarray(d[split]), columns=list(d["features"]))


def n_distinct(x, decimals: int = DECIMALS) -> int:
    """Number of distinct values after rounding (NaN ignored)."""
    v = np.asarray(x, dtype=float)
    v = v[~np.isnan(v)]
    return int(np.unique(np.round(v, decimals)).size)


def infer_kinds(train_df: pd.DataFrame, decimals: int = DECIMALS,
                discrete_max: int = DISCRETE_MAX) -> dict[str, str]:
    """``{channel: "constant" | "discrete" | "continuous"}`` from normal training data."""
    out = {}
    for c in train_df.columns:
        v = train_df[c].to_numpy(dtype=float)
        n = n_distinct(v, decimals)
        if n <= 1 or np.nanstd(v) == 0:
            out[c] = "constant"
        elif n <= discrete_max:
            out[c] = "discrete"
        else:
            out[c] = "continuous"
    return out


def responsiveness(train_df: pd.DataFrame, lag: int = RESP_LAG,
                   kinds: dict[str, str] | None = None) -> dict[str, float]:
    """``std(x[t] - x[t - lag]) / std(x)`` for the continuous channels only."""
    kinds = infer_kinds(train_df) if kinds is None else kinds
    out = {}
    for c in train_df.columns:
        if kinds[c] != "continuous":
            continue
        v = train_df[c].to_numpy(dtype=float)
        sd = np.nanstd(v)
        out[c] = float(np.nanstd(v[lag:] - v[:-lag]) / sd) if sd > 0 else 0.0
    return out


def switch_events(series_df: pd.DataFrame, discrete_cols, decimals: int = DECIMALS
                  ) -> dict[str, np.ndarray]:
    """``{column: seconds where it changes value}`` (row t with x[t] != x[t-1]).

    Past-only: second t is known once x[t] is read, so this can run online.
    Values are rounded first, so float noise is not a switch.
    """
    out = {}
    for c in discrete_cols:
        v = np.round(series_df[c].to_numpy(dtype=float), decimals)
        out[c] = (np.flatnonzero(v[1:] != v[:-1]) + 1).astype(np.int64)
    return out


def diff_rule_channels(train_df: pd.DataFrame, rule: str, resp_min: float = RESP_MIN,
                       lag: int = RESP_LAG) -> list[str]:
    """Channels (in column order) that get a difference channel under ``D1`` / ``D2``."""
    if rule not in DIFF_RULES:
        raise ValueError(f"rule must be one of {DIFF_RULES}")
    kinds = infer_kinds(train_df)
    resp = responsiveness(train_df, lag, kinds)
    if rule == "D1":
        return [c for c in train_df.columns if kinds[c] == "continuous"]
    return [c for c in train_df.columns if kinds[c] == "continuous" and resp[c] >= resp_min]


def profile_table(train_df: pd.DataFrame) -> pd.DataFrame:
    """One row per channel: n_distinct, std, inferred kind, responsiveness."""
    kinds = infer_kinds(train_df)
    resp = responsiveness(train_df, kinds=kinds)
    return pd.DataFrame({
        "channel": list(train_df.columns),
        "n_distinct": [n_distinct(train_df[c]) for c in train_df.columns],
        "std": [float(np.nanstd(train_df[c].to_numpy(float))) for c in train_df.columns],
        "kind": [kinds[c] for c in train_df.columns],
        "responsiveness": [resp.get(c, np.nan) for c in train_df.columns],
    })
