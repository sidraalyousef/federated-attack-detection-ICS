"""HAI 23.05 preprocessing: load, check, split, scale, plus segment-safe windows.

Input: the merged files in ``data/raw/hai/`` (see the README there):

* ``train.csv``: normal data, 4 separate recordings stacked, marked by ``segment`` (1-4);
* ``test1.csv`` / ``test2.csv``: attack files with a 0/1 ``label`` column.

The steps mirror ``prepare_swat`` (see ``PREPROCESSING.md``), with two differences:

1. **Segments.** The training recordings have gaps of days between them, and the
   two test files are ~3.7 days apart. Every array keeps a ``*_segments`` vector
   (one id per row), and windows / difference channels must never cross a
   segment boundary. ``make_windows`` from ``preprocessing`` does NOT know about
   segments: use :func:`make_segment_windows` for ``train`` and ``val``. Each
   test file on its own is contiguous, so :func:`select_test` gives a
   SWaT-style dict where ``make_windows(d["attack"])`` is safe.
2. **No warm-up, no hand-picked exclusions.** Nothing on HAI is chosen after
   looking at labels. Dropped: channels that are constant in the training data.
   This is stricter than SWaT, which keeps a channel if it changes in the attack
   file: on HAI, P2_Emerg and P2_OnOff never change in normal data and change only
   during test2 attacks, so keeping them would let the test values pick inputs.

Validation: the last ``VAL_FRAC`` (15%) of **each** training segment, so the
alarm threshold sees all four recording periods. Min-max scaling is fitted on
the training part only.

    d = prepare_hai("data/raw/hai")
    tw = make_segment_windows(d["train"], d["train_segments"])            # stride 10
    vw = make_segment_windows(d["val"], d["val_segments"], stride=1)
    t2 = select_test(d, "test2")       # d["attack"] etc. for test2 only
    aw = make_windows(t2["attack"], stride=1)

Build the cached arrays once from the repo root::

    python -m src.data_loaders.hai
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .differences import LAG, differences
from .preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, apply_minmax, fit_minmax

TRAIN_FILE = "train.csv"
TEST_FILES = {"test1": "test1.csv", "test2": "test2.csv"}
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
VAL_FRAC = 0.15
WARMUP_S = 0                       # rows dropped at the start of each training segment
NON_FEATURES = ("timestamp", "segment", "label")


# ----------------------------------------------------------------------------- loading

def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIME_FORMAT)
    return df


def check_continuous(timestamps, segments) -> None:
    """Raise unless every segment is one row per second with no gaps or repeats."""
    ts = pd.to_datetime(np.asarray(timestamps))
    for s, e in segment_bounds(segments):
        step = np.diff(ts[s:e].values).astype("timedelta64[s]").astype(np.int64)  # unit-independent (pandas 3)
        if step.size and not (step == 1).all():
            bad = int(np.flatnonzero(step != 1)[0]) + s
            raise ValueError(f"time gap or repeat inside a segment near row {bad} ({ts[bad]})")


def load_hai(raw_dir) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read ``train.csv`` and both test files; check columns, labels and continuity."""
    raw_dir = Path(raw_dir)
    train = _read(raw_dir / TRAIN_FILE)
    if "segment" not in train.columns:
        raise ValueError("train.csv has no 'segment' column: use the merged files (see data/raw/hai/README.md)")
    tests = {}
    for k, (name, fname) in enumerate(TEST_FILES.items(), start=1):
        t = _read(raw_dir / fname)
        if "label" not in t.columns:
            raise ValueError(f"{fname} has no 'label' column")
        if not set(np.unique(t["label"])) <= {0, 1}:
            raise ValueError(f"{fname}: labels must be 0/1")
        t.insert(1, "segment", k)
        tests[name] = t
    feats = [c for c in train.columns if c not in NON_FEATURES]
    for name, t in tests.items():
        missing = set(feats) - set(t.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)[:5]} ...")
    check_continuous(train["timestamp"], train["segment"])
    for t in tests.values():
        check_continuous(t["timestamp"], t["segment"])
    return train, tests


# ----------------------------------------------------------------------------- segments

def segment_bounds(segments) -> list[tuple[int, int]]:
    """``(start, end)`` row ranges of consecutive equal segment ids, end exclusive."""
    seg = np.asarray(segments)
    if seg.size == 0:
        return []
    cuts = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    edges = [0, *cuts.tolist(), seg.size]
    return list(zip(edges[:-1], edges[1:]))


def split_normal_segments(train: pd.DataFrame, warmup: int = WARMUP_S,
                          val_frac: float = VAL_FRAC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per segment: drop ``warmup`` rows, then first part train, last ``val_frac`` val."""
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be in (0, 1)")
    tr, va = [], []
    for s, e in segment_bounds(train["segment"]):
        seg = train.iloc[s + warmup:e]
        n_val = round(len(seg) * val_frac)
        if n_val < 1 or len(seg) - n_val < 1:
            raise ValueError("segment too short for this val_frac / warmup")
        tr.append(seg.iloc[:-n_val])
        va.append(seg.iloc[-n_val:])
    return pd.concat(tr, ignore_index=True), pd.concat(va, ignore_index=True)


# ----------------------------------------------------------------------------- main entry

def prepare_hai(raw_dir, warmup: int = WARMUP_S, val_frac: float = VAL_FRAC) -> dict:
    """Load, drop channels constant in train, split per segment, min-max scale on train.

    Same keys as ``prepare_swat`` (``attack`` = test1 and test2 stacked), plus
    ``train_segments``, ``val_segments``, ``attack_segments`` (1 = test1,
    2 = test2) and ``test_names``. Do not cut windows across segments.
    """
    train_raw, tests = load_hai(raw_dir)
    train, val = split_normal_segments(train_raw, warmup, val_frac)
    attack = pd.concat(list(tests.values()), ignore_index=True)

    sensors = [c for c in train_raw.columns if c not in NON_FEATURES]
    dropped_constant = [c for c in sensors if train[c].nunique() == 1]  # train only: no test peek
    features = [c for c in sensors if c not in dropped_constant]

    lo, rng = fit_minmax(train[features].to_numpy(np.float64))

    def scale(df):
        return apply_minmax(df[features].to_numpy(np.float64), lo, rng)

    return {
        "features": features,
        "dropped": list(dropped_constant),
        "dropped_constant": dropped_constant,
        "excluded": [],
        "scaler": (lo, rng),
        "train": scale(train),
        "val": scale(val),
        "attack": scale(attack),
        "train_timestamps": train["timestamp"].to_numpy(),
        "val_timestamps": val["timestamp"].to_numpy(),
        "attack_timestamps": attack["timestamp"].to_numpy(),
        "attack_labels": attack["label"].to_numpy(np.int8),
        "train_segments": train["segment"].to_numpy(np.int8),
        "val_segments": val["segment"].to_numpy(np.int8),
        "attack_segments": attack["segment"].to_numpy(np.int8),
        "test_names": list(TEST_FILES),
        "warmup": warmup,
        "val_frac": val_frac,
    }


def select_test(d: dict, name: str) -> dict:
    """Copy of ``d`` whose ``attack`` keys hold one test file only (contiguous)."""
    names = list(d["test_names"])
    if name not in names:
        raise ValueError(f"name must be one of {names}")
    rows = np.flatnonzero(np.asarray(d["attack_segments"]) == names.index(name) + 1)
    s, e = int(rows[0]), int(rows[-1]) + 1
    out = dict(d)
    for k in ("attack", "attack_timestamps", "attack_labels", "attack_segments"):
        out[k] = d[k][s:e]
    out["test_name"] = name
    return out


# ----------------------------------------------------------------------------- windows

class SegmentWindows:
    """Windows that never cross a segment boundary; behaves like ``make_windows``.

    ``len(w)``, ``w.shape`` = ``(n, window, features)``, ``w[i]``, ``w[a:b]`` and
    ``w[index_array]`` all work, so ``train_ae`` / ``score_windows`` accept it.
    Indexing with a slice or array returns a new array (a copy), one batch at a time.
    ``starts`` / ``end_rows`` give the first / last row of each window in ``x``.
    """

    def __init__(self, x: np.ndarray, starts: np.ndarray, window: int):
        self.x = x
        self.starts = np.asarray(starts, dtype=np.int64)
        self.window = window
        self._offsets = np.arange(window)

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.starts), self.window, self.x.shape[1])

    @property
    def end_rows(self) -> np.ndarray:
        return self.starts + self.window - 1

    def __getitem__(self, idx):
        st = self.starts[idx]
        if np.ndim(st) == 0:
            return self.x[int(st):int(st) + self.window]
        return self.x[st[:, None] + self._offsets]

    def __array__(self, dtype=None, copy=None):
        a = self[np.arange(len(self))]
        return a.astype(dtype) if dtype is not None else a


def window_starts(segments, window: int = WINDOW, stride: int = TRAIN_STRIDE) -> np.ndarray:
    """Start rows of all windows that fit inside one segment. The stride restarts
    at each segment (a segment shorter than ``window`` gives no windows)."""
    out = [np.arange(s, e - window + 1, stride) for s, e in segment_bounds(segments)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def make_segment_windows(x, segments, window: int = WINDOW,
                         stride: int = TRAIN_STRIDE) -> SegmentWindows:
    """Segment-safe version of ``make_windows``. Use ``stride=EVAL_STRIDE`` to score."""
    x = np.asarray(x)
    if len(x) != len(segments):
        raise ValueError("x and segments must have the same length")
    return SegmentWindows(x, window_starts(segments, window, stride), window)


def segment_scores_to_points(window_scores, windows: SegmentWindows) -> np.ndarray:
    """One score per row: each window's score goes to its last row (``mode="last"``).
    Rows with no window ending on them (the first ``window - 1`` of each segment)
    are NaN; drop them with ``src.eval.drop_nan`` before evaluating."""
    w = np.asarray(window_scores, dtype=float).ravel()
    if w.size != len(windows):
        raise ValueError(f"got {w.size} window scores for {len(windows)} windows")
    out = np.full(len(windows.x), np.nan)
    out[windows.end_rows] = w
    return out


# ----------------------------------------------------------------------------- differences

def add_differences_hai(d: dict, lag: int = LAG, only=None) -> dict:
    """``add_differences`` for HAI: ``x(t) - x(t - lag)`` computed inside each segment
    (the first ``lag`` rows of every segment are 0), scaled by the max absolute
    value on train. Column order and names match ``add_differences``."""
    feats = list(d["features"])
    if only is None:
        cols = np.arange(len(feats))
    else:
        missing = set(only) - set(feats)
        if missing:
            raise ValueError(f"unknown features in only: {sorted(missing)}")
        keep = set(only)
        cols = np.array([i for i, f in enumerate(feats) if f in keep], dtype=int)

    def seg_diff(x, segments):
        x = np.asarray(x)[:, cols]
        out = np.zeros(x.shape, dtype=np.float64)
        for s, e in segment_bounds(segments):
            out[s:e] = differences(x[s:e], lag)
        return out

    diffs = {k: seg_diff(d[k], d[f"{k}_segments"]) for k in ("train", "val", "attack")}
    scale = np.abs(diffs["train"]).max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    out = dict(d)
    for k, dk in diffs.items():
        out[k] = np.hstack([d[k], (dk / scale).astype(np.float32)]).astype(np.float32)
    out["features"] = feats + [f"d{lag}_{feats[i]}" for i in cols]
    out["diff_scale"] = scale
    out["diff_lag"] = lag
    return out


# ----------------------------------------------------------------------------- cache

def save_npz(d: dict, path) -> None:
    np.savez(path, train=d["train"], val=d["val"], attack=d["attack"],
             labels=d["attack_labels"], features=np.array(d["features"]),
             train_segments=d["train_segments"], val_segments=d["val_segments"],
             attack_segments=d["attack_segments"],
             train_timestamps=d["train_timestamps"], val_timestamps=d["val_timestamps"],
             attack_timestamps=d["attack_timestamps"])


def summary(d: dict) -> pd.DataFrame:
    """Rows and hours per split and segment, plus attack rows for the tests."""
    rows = []
    for part in ("train", "val", "attack"):
        for s, e in segment_bounds(d[f"{part}_segments"]):
            name = d["test_names"][d["attack_segments"][s] - 1] if part == "attack" \
                else f"segment {d[f'{part}_segments'][s]}"
            ts = d[f"{part}_timestamps"]
            rows.append({"part": part, "piece": name, "rows": e - s, "hours": round((e - s) / 3600, 1),
                         "start": pd.Timestamp(ts[s]), "end": pd.Timestamp(ts[e - 1]),
                         "attack_rows": int(d["attack_labels"][s:e].sum()) if part == "attack" else 0})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Build data/processed/hai_scaled.npz")
    p.add_argument("--raw-dir", default="data/raw/hai")
    p.add_argument("--out", default="data/processed/hai_scaled.npz")
    args = p.parse_args()
    d = prepare_hai(args.raw_dir)
    print(f"{len(d['features'])} channels kept, {len(d['dropped'])} constant dropped: {d['dropped']}")
    print(summary(d).to_string(index=False))
    save_npz(d, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
