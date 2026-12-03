"""Diagnostic: where do false alarms fall relative to the attacks?

Everything here uses the attack labels to know where an attack ended, so it
is a diagnostic only. Report it in its own clearly labelled table; it must
never replace the headline false-alarm rate.

Conventions:

* ``labels`` are per-second 0/1 attack labels, ``groups`` the client of each
  second. Each client is a contiguous block and an independent stream: nothing
  here ever crosses a client boundary.
* An attack is a run of attack seconds inside one client, ``(start, end)``
  with ``end`` exclusive. "Time since attack end" of a normal second ``t`` is
  ``t - end`` of the most recent attack of the same client, so the first
  normal second after an attack has 0.
* ``alarms`` is a boolean array (``scores > threshold``; NaN scores are not
  alarms). Normal seconds whose score is NaN (warm-up) should be excluded with
  ``valid`` so that rates match the headline false-alarm rate.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .metrics import get_segments

BINS = (0, 900, 1800, 3600, np.inf)


def client_blocks(groups) -> list[tuple[int, int]]:
    """``(start, end)`` of each contiguous run of equal ``groups`` values, end exclusive."""
    g = np.asarray(groups)
    if len(g) == 0:
        return []
    cuts = np.flatnonzero(g[1:] != g[:-1]) + 1
    edges = np.concatenate(([0], cuts, [len(g)]))
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def attacks(labels, groups) -> list[tuple[int, int]]:
    """Attack segments ``(start, end)`` in global indices, never crossing a client boundary."""
    y = np.asarray(labels).astype(int)
    out = []
    for a, b in client_blocks(groups):
        out += [(a + s, a + e) for s, e in get_segments(y[a:b])]
    return out


def time_since_attack_end(labels, groups) -> np.ndarray:
    """Seconds since the most recent attack in the same client ended.

    NaN on attack seconds, ``inf`` on normal seconds before the client's first
    attack.
    """
    y = np.asarray(labels).astype(int)
    out = np.full(len(y), np.inf)
    for a, b in client_blocks(groups):
        for s, e in get_segments(y[a:b]):
            out[a + e:b] = np.arange(b - a - e, dtype=float)   # overwritten by later attacks
    out[y == 1] = np.nan
    return out


def _bin_names(bins) -> list[str]:
    def fmt(x):
        return "inf" if np.isinf(x) else str(int(x))
    return [f"[{fmt(lo)}, {fmt(hi)})" for lo, hi in zip(bins[:-1], bins[1:])]


def false_alarm_breakdown(alarms, labels, groups, bins: Sequence[float] = BINS,
                          valid=None) -> list[dict]:
    """False alarms on normal seconds, per bin of time since the last attack ended.

    One row per bin of ``bins`` (left-closed, right-open) plus a row
    ``"before first attack"`` and a row ``"clean"`` = last bin + before first
    attack (the last bin should end at ``inf``). Each row has ``normal_s``,
    ``false_alarm_s``, ``fa_rate`` (false alarms / normal seconds in the bin)
    and ``fa_share`` (share of ALL false-alarm seconds). The shares of the bins
    plus "before first attack" sum to 1. ``valid`` (optional bool mask) drops
    seconds, e.g. NaN warm-up scores.
    """
    al = np.asarray(alarms).astype(bool)
    y = np.asarray(labels).astype(int)
    if al.shape != y.shape:
        raise ValueError("alarms and labels must have the same shape")
    keep = (y == 0) if valid is None else (y == 0) & np.asarray(valid, dtype=bool)
    tsa = time_since_attack_end(y, groups)
    total_fa = int((al & keep).sum())
    rows = []

    def row(name, mask):
        n = int((mask & keep).sum())
        fa = int((mask & keep & al).sum())
        rows.append({"bin": name, "normal_s": n, "false_alarm_s": fa,
                     "fa_rate": fa / n if n else float("nan"),
                     "fa_share": fa / total_fa if total_fa else float("nan")})

    finite = np.isfinite(tsa)
    for name, lo, hi in zip(_bin_names(bins), bins[:-1], bins[1:]):
        row(name, finite & (tsa >= lo) & (tsa < hi))
    before = np.isinf(tsa)
    row("before first attack", before)
    row("clean", before | (finite & (tsa >= bins[-2])))
    return rows


def alarm_events(alarms, groups, gap: int) -> list[tuple[int, int]]:
    """Merge alarm seconds into events ``(start, end)``, end exclusive.

    Two alarm seconds ``i < j`` of the same client are in the same event if
    ``j - i < gap``. Events never cross a client boundary.
    """
    al = np.asarray(alarms).astype(bool)
    events = []
    for a, b in client_blocks(groups):
        idx = a + np.flatnonzero(al[a:b])
        if len(idx) == 0:
            continue
        breaks = np.flatnonzero(np.diff(idx) >= gap)
        starts = np.concatenate(([idx[0]], idx[breaks + 1]))
        ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
        events += [(int(s), int(e)) for s, e in zip(starts, ends)]
    return events


def classify_events(events, labels, groups, recovery: int = 900) -> list[str]:
    """Label each event ``"attack"``, ``"recovery"`` or ``"false"``.

    ``"attack"`` if it overlaps any attack second; else ``"recovery"`` if it
    starts less than ``recovery`` seconds after an attack of the same client
    ended; else ``"false"``.
    """
    y = np.asarray(labels).astype(int)
    tsa = time_since_attack_end(y, groups)
    out = []
    for s, e in events:
        if y[s:e].any():
            out.append("attack")
        elif tsa[s] < recovery:
            out.append("recovery")
        else:
            out.append("false")
    return out


def attack_gaps(labels, groups) -> list[dict]:
    """Per attack: client, start, end, length and the gap since the previous attack.

    ``gap_s`` is seconds between the previous attack's end and this attack's
    start in the same client (``inf`` for a client's first attack).
    """
    y = np.asarray(labels).astype(int)
    g = np.asarray(groups)
    out, prev_end = [], {}
    for s, e in attacks(y, g):
        c = g[s].item() if hasattr(g[s], "item") else g[s]
        out.append({"client": c, "start": s, "end": e, "length_s": e - s,
                    "gap_s": float(s - prev_end[c]) if c in prev_end else float("inf")})
        prev_end[c] = e
    return out


# --------------------------------------------------------------------------
# Alarm statistics used in the result tables
# --------------------------------------------------------------------------
def alarms(scores, level: float = 1.0) -> np.ndarray:
    """``scores > level`` as booleans; NaN never alarms."""
    s = np.asarray(scores, dtype=float)
    return np.where(np.isnan(s), False, s > level)


def detection_delays(alarm, labels) -> np.ndarray:
    """Per attack (``get_segments`` order): seconds from the attack's first
    second to its first alarm inside the attack; NaN if it is missed."""
    a = np.asarray(alarm, dtype=bool)
    y = np.asarray(labels).astype(int)
    if a.shape != y.shape:
        raise ValueError("alarm and labels must have the same shape")
    out = []
    for s, e in get_segments(y):
        hit = np.flatnonzero(a[s:e])
        out.append(float(hit[0]) if hit.size else np.nan)
    return np.asarray(out, dtype=float)


def false_events_per_day(alarm, labels, groups, valid, gap: int = 60,
                         recovery: int = 900) -> float:
    """False alarm events per day of normal operation: alarm seconds less than
    ``gap`` s apart are one event (never across clients); an event is "false"
    if it overlaps no attack and starts at least ``recovery`` s after an attack
    ended. Divided by the number of valid normal seconds / 86 400."""
    ev = alarm_events(alarm, groups, gap)
    cls = classify_events(ev, labels, groups, recovery=recovery)
    days = ((np.asarray(labels).astype(int) == 0) & np.asarray(valid)).sum() / 86_400
    return sum(c == "false" for c in cls) / days if days else float("nan")
