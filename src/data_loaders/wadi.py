"""WADI.A1 (Oct 2017) preprocessing: load, label, clean, split, scale.

Input files in ``data/raw/wadi/`` (as downloaded from iTrust):

* ``WADI_14days.csv``: 14 days of normal operation, 1 row per second, 4 banner lines on top;
* ``WADI_attackdata.csv``: 2 days (9 Oct 18:00 - 11 Oct 18:00) with 15 attacks, NO label column.

Labels come from iTrust's ``attack_description.xlsx`` (table below). The sheet has typos in
its date column (1947, 2017-07-11); the attack file only covers 9-11 Oct, so rows 11-15
are 11 Oct. Where one attack has two parts (3 and 7), the label covers both: attack 7
runs to 15:00:32 (its 2MV003 part), not 14:59:55 as in some public label files. Both ends
are inclusive. This gives 9,985 attack seconds out of 172,801.

Cleaning mirrors ``prepare_hai`` (rules use the normal training data only, no labels):

1. Drop columns that are more than half empty in the normal file (4 columns, all empty).
2. Fill the few remaining gaps with the last value seen (forward fill, then backward fill
   for a gap at the very start), inside each file.
3. Drop the first 6 hours of the normal file (warm-up, as for SWaT and as in GDN).
4. Split the rest in time: first 85% train, last 15% validation.
5. Drop channels that are constant in the training part.
6. Drop ``EXCLUDE``: 2B_AIT_002_PV reads 8.5-38.8 in the normal file but sits at ~8,100 for
   55% of the attack file, attacks or not (a sensor fault). Like SWaT's P201/P403 it only
   makes false alarms. POST-HOC: added after the first run with all channels, where it set
   43,190 of the alarms (``experiments/conv_ae_wadi/NOTES.md``). Other WADI papers drop the
   same column (e.g. AnomalyBERT, "out-of-range values in the test set").
7. Min-max scale with ranges fitted on the training part only.

The output has the same keys as ``prepare_hai`` with one segment everywhere, so the HAI
helpers (``add_differences_hai``, ``make_segment_windows``) work unchanged.

    python -m src.data_loaders.wadi          # writes data/processed/wadi_scaled.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .hai import save_npz as _save_hai_npz
from .preprocessing import apply_minmax, fit_minmax

NORMAL_FILE = "WADI_14days.csv"
ATTACK_FILE = "WADI_attackdata.csv"
NORMAL_BANNER_ROWS = 4
TIME_FORMAT = "%m/%d/%Y %I:%M:%S.%f %p"
WARMUP_S = 21_600
VAL_FRAC = 0.15
MAX_NAN_FRAC = 0.5
EXCLUDE = ("2B_AIT_002_PV",)   # sensor fault in the attack file, see step 6

# (attack id, start, end), local plant time, both ends inclusive. From attack_description.xlsx.
ATTACKS = [
    (1, "2017-10-09 19:25:00", "2017-10-09 19:50:16"),   # 1MV001
    (2, "2017-10-10 10:24:10", "2017-10-10 10:34:00"),   # 1FIT001
    (3, "2017-10-10 10:55:00", "2017-10-10 11:24:00"),   # 2LIT002 (+ 1AIT001 11:07:46-11:12:15)
    (5, "2017-10-10 11:30:40", "2017-10-10 11:44:50"),   # 2MCV101-601
    (6, "2017-10-10 13:39:30", "2017-10-10 13:50:40"),   # 2MCV101, 2MCV201
    (7, "2017-10-10 14:48:17", "2017-10-10 15:00:32"),   # 1AIT002 to 14:59:55 + 2MV003 14:53:44-15:00:32
    (8, "2017-10-10 17:40:00", "2017-10-10 17:49:40"),   # 2MCV007
    (9, "2017-10-11 10:55:00", "2017-10-11 10:56:27"),   # 1P005 / 1P006
    (10, "2017-10-11 11:17:54", "2017-10-11 11:31:20"),  # 1MV001
    (11, "2017-10-11 11:36:31", "2017-10-11 11:47:00"),  # 2MCV007
    (12, "2017-10-11 11:59:00", "2017-10-11 12:05:00"),  # 2MCV007
    (13, "2017-10-11 12:07:30", "2017-10-11 12:10:52"),  # 2PIC003
    (14, "2017-10-11 12:16:00", "2017-10-11 12:25:36"),  # 1P001, 1P003
    (15, "2017-10-11 15:26:30", "2017-10-11 15:37:00"),  # 2LIT002
]
EXPECTED_ATTACK_ROWS = 9_985


def _read(path, skiprows: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=skiprows, low_memory=False)
    df.columns = [str(c).strip().split("\\")[-1] for c in df.columns]   # drop the historian path
    ts = pd.to_datetime(df["Date"].str.strip() + " " + df["Time"].str.strip(), format=TIME_FORMAT)
    df = df.drop(columns=["Row", "Date", "Time"])
    df.insert(0, "timestamp", ts)
    return df


def attack_labels(timestamps) -> np.ndarray:
    ts = pd.to_datetime(np.asarray(timestamps))
    y = np.zeros(len(ts), dtype=np.int8)
    for _, s, e in ATTACKS:
        y[(ts >= pd.Timestamp(s)) & (ts <= pd.Timestamp(e))] = 1
    return y


def check_continuous(ts, name: str) -> None:
    step = np.diff(pd.to_datetime(np.asarray(ts)).values).astype("timedelta64[s]").astype(np.int64)
    if not (step == 1).all():
        bad = int(np.flatnonzero(step != 1)[0])
        raise ValueError(f"{name}: time gap or repeat near row {bad}")


def prepare_wadi(raw_dir, warmup: int = WARMUP_S, val_frac: float = VAL_FRAC, exclude=EXCLUDE) -> dict:
    raw_dir = Path(raw_dir)
    normal = _read(raw_dir / NORMAL_FILE, skiprows=NORMAL_BANNER_ROWS)
    attack = _read(raw_dir / ATTACK_FILE)
    sensors = [c for c in normal.columns if c != "timestamp"]
    if [c for c in attack.columns if c != "timestamp"] != sensors:
        raise ValueError("normal and attack files have different columns")
    check_continuous(normal["timestamp"], NORMAL_FILE)
    check_continuous(attack["timestamp"], ATTACK_FILE)

    empty = [c for c in sensors if normal[c].isna().mean() > MAX_NAN_FRAC]
    sensors = [c for c in sensors if c not in empty]
    for df in (normal, attack):
        df[sensors] = df[sensors].ffill().bfill()

    normal = normal.iloc[warmup:].reset_index(drop=True)
    n_val = round(len(normal) * val_frac)
    train, val = normal.iloc[:-n_val], normal.iloc[-n_val:]

    constant = [c for c in sensors if train[c].nunique() == 1]       # train only: no test peek
    excluded = [c for c in exclude if c in sensors and c not in constant]
    features = [c for c in sensors if c not in constant and c not in excluded]
    lo, rng = fit_minmax(train[features].to_numpy(np.float64))

    def scale(df):
        return apply_minmax(df[features].to_numpy(np.float64), lo, rng)

    labels = attack_labels(attack["timestamp"])
    if int(labels.sum()) != EXPECTED_ATTACK_ROWS:
        raise ValueError(f"expected {EXPECTED_ATTACK_ROWS} attack seconds, got {int(labels.sum())}")
    one = lambda df: np.ones(len(df), dtype=np.int8)                   # noqa: E731
    return {
        "features": features,
        "dropped": empty + constant + excluded,
        "dropped_empty": empty,
        "dropped_constant": constant,
        "excluded": excluded,
        "scaler": (lo, rng),
        "train": scale(train), "val": scale(val), "attack": scale(attack),
        "train_timestamps": train["timestamp"].to_numpy(),
        "val_timestamps": val["timestamp"].to_numpy(),
        "attack_timestamps": attack["timestamp"].to_numpy(),
        "attack_labels": labels,
        "train_segments": one(train), "val_segments": one(val), "attack_segments": one(attack),
        "test_names": ["wadi"],
        # raw values of the constant-in-train channels, for src.eval.constant_rule (not model inputs)
        "constant_train": train[constant].to_numpy(np.float64),
        "constant_val": val[constant].to_numpy(np.float64),
        "constant_attack": attack[constant].to_numpy(np.float64),
        "warmup": warmup, "val_frac": val_frac,
    }


def save_npz(d: dict, path) -> None:
    """``hai.save_npz`` plus the raw constant channels (``constant_*``), in one file."""
    _save_hai_npz(d, path)
    z = dict(np.load(path, allow_pickle=False))
    z.update(constant_features=np.array(d["dropped_constant"]), constant_train=d["constant_train"],
             constant_val=d["constant_val"], constant_attack=d["constant_attack"])
    np.savez(path, **z)


def main() -> None:
    p = argparse.ArgumentParser(description="Build data/processed/wadi_scaled.npz")
    p.add_argument("--raw-dir", default="data/raw/wadi")
    p.add_argument("--out", default="data/processed/wadi_scaled.npz")
    p.add_argument("--keep-all", action="store_true", help="do not drop EXCLUDE (the first, all-channel run)")
    a = p.parse_args()
    d = prepare_wadi(a.raw_dir, exclude=() if a.keep_all else EXCLUDE)
    print(f"{len(d['features'])} channels kept; dropped {len(d['dropped_empty'])} empty: {d['dropped_empty']}; "
          f"{len(d['dropped_constant'])} constant in train: {d['dropped_constant']}; excluded: {d['excluded']}")
    print(f"train {len(d['train'])} s, val {len(d['val'])} s, attack {len(d['attack'])} s "
          f"({int(d['attack_labels'].sum())} attack seconds, {d['attack_labels'].mean():.2%})")
    save_npz(d, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
