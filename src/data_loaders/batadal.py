"""BATADAL (simulated C-Town water distribution network): load, label, split, scale.

Input files in ``data/raw/batadal/`` (from https://www.batadal.net/data.html):

* ``BATADAL_dataset03.csv``: one year of normal operation, 1 row per HOUR;
* ``BATADAL_dataset04.csv``: six months with 7 attacks.

Labels come from the attack table published with dataset04 (``ATTACKS`` below,
both ends inclusive, 492 hours), NOT from its ``ATT_FLAG`` column: that column
marks only 219 of those hours, misses attacks 2 and 7 entirely, and uses -999
for "not labelled".

Steps (no rule looks at the attack file):

1. Split the normal year in time: first 85% train, last 15% validation.
2. Drop channels that are constant in the training part; their raw values are
   kept as ``constant_*`` for ``src.eval.constant_rule`` (PU3 is off all year
   in normal data and is switched on by attacks).
3. Min-max scale with ranges fitted on the training part only.

Rows are hours, so windows are ``WINDOW`` = 24 (one day), stride 1.

The output has the same keys as ``prepare_wadi``, so ``make_segment_windows``
(pass ``window=WINDOW, stride=TRAIN_STRIDE``) works unchanged.

    python -m src.data_loaders.batadal   # writes data/processed/batadal_scaled.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import apply_minmax, fit_minmax
from .wadi import save_npz

RAW_DIR = "data/raw/batadal"
NORMAL_FILE = "BATADAL_dataset03.csv"
ATTACK_FILE = "BATADAL_dataset04.csv"
TIME_FORMAT = "%d/%m/%y %H"
VAL_FRAC = 0.15
WINDOW = 24          # hours (rows)
TRAIN_STRIDE = 1

# (id, first hour, last hour), from Attacks_TrainingDataset2
ATTACKS = [
    (1, "2016-09-13 23:00", "2016-09-16 00:00"),   # L_T7 thresholds, PU10/PU11
    (2, "2016-09-26 11:00", "2016-09-27 10:00"),   # as 1, wider replay
    (3, "2016-10-09 09:00", "2016-10-11 20:00"),   # L_T1 altered, T1 overflows
    (4, "2016-10-29 19:00", "2016-11-02 16:00"),   # as 3, wider replay
    (5, "2016-11-26 17:00", "2016-11-29 04:00"),   # PU7 speed 0.9
    (6, "2016-12-06 07:00", "2016-12-10 04:00"),   # PU7 speed 0.7
    (7, "2016-12-14 15:00", "2016-12-19 04:00"),   # as 6, replay
]


def load_batadal(path) -> pd.DataFrame:
    """One BATADAL CSV: ``timestamp``, the sensor columns and ``att_flag``."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    ts = pd.to_datetime(df.pop("DATETIME").str.strip(), format=TIME_FORMAT)
    flag = df.pop("ATT_FLAG")
    step = ts.diff().dropna()
    if not (step == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{path}: rows are not one per hour")
    if df.isna().any().any():
        raise ValueError(f"{path}: missing values")
    df.insert(0, "timestamp", ts)
    df["att_flag"] = flag
    return df


def attack_ids(timestamps) -> np.ndarray:
    """Attack number (1-7) for every row, 0 outside all attack windows."""
    ts = pd.to_datetime(np.asarray(timestamps))
    out = np.zeros(len(ts), dtype=np.int8)
    for i, start, end in ATTACKS:
        out[(ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))] = i
    return out


def prepare_batadal(raw_dir=RAW_DIR, val_frac: float = VAL_FRAC) -> dict:
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be in (0, 1)")
    raw_dir = Path(raw_dir)
    normal = load_batadal(raw_dir / NORMAL_FILE)
    attack = load_batadal(raw_dir / ATTACK_FILE)
    sensors = [c for c in normal.columns if c not in ("timestamp", "att_flag")]
    if list(attack.columns) != list(normal.columns):
        raise ValueError("normal and attack files have different columns")

    n_val = round(len(normal) * val_frac)
    train, val = normal.iloc[:-n_val], normal.iloc[-n_val:]
    constant = [c for c in sensors if train[c].nunique() == 1]
    features = [c for c in sensors if c not in constant]
    lo, rng = fit_minmax(train[features].to_numpy(np.float64))

    ids = attack_ids(attack["timestamp"])
    out = {
        "features": features,
        "dropped": constant,
        "dropped_constant": constant,
        "excluded": [],
        "scaler": (lo, rng),
        "attack_labels": (ids > 0).astype(np.int8),
        "attack_ids": ids,
        "test_names": ["dataset04"],
        "val_frac": val_frac,
    }
    for key, df in (("train", train), ("val", val), ("attack", attack)):
        out[key] = apply_minmax(df[features].to_numpy(np.float64), lo, rng)
        out[f"constant_{key}"] = df[constant].to_numpy(np.float64)
        out[f"{key}_timestamps"] = df["timestamp"].to_numpy()
        out[f"{key}_segments"] = np.ones(len(df), dtype=np.int8)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build data/processed/batadal_scaled.npz")
    p.add_argument("--raw-dir", default=RAW_DIR)
    p.add_argument("--out", default="data/processed/batadal_scaled.npz")
    a = p.parse_args()
    d = prepare_batadal(a.raw_dir)
    print(f"{len(d['features'])} channels kept, {len(d['dropped'])} constant in train: {d['dropped']}")
    print(f"train {len(d['train'])} h, val {len(d['val'])} h, test {len(d['attack'])} h "
          f"({int(d['attack_labels'].sum())} attack hours)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_npz(d, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
