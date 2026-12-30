import numpy as np
import pandas as pd
import pytest

from src.data_loaders.batadal import (ATTACK_FILE, ATTACKS, NORMAL_FILE, TRAIN_STRIDE, WINDOW,
                                      attack_ids, load_batadal, prepare_batadal)
from src.data_loaders.hai import make_segment_windows


def write(path, start, n, level, pump):
    ts = pd.date_range(start, periods=n, freq="h")
    pd.DataFrame({"DATETIME": ts.strftime("%d/%m/%y %H"), " L_T1": level, " F_PU3": pump,
                  " ATT_FLAG": -999}).to_csv(path, index=False)


@pytest.fixture
def raw(tmp_path):
    write(tmp_path / NORMAL_FILE, "2014-01-06", 200, np.arange(200.0), 0.0)
    pump = np.where(np.arange(48) < 24, 0.0, 5.0)
    write(tmp_path / ATTACK_FILE, "2016-09-13", 48, 340.0, pump)
    return tmp_path


def test_attack_windows_are_inclusive_and_total_492_hours():
    ts = pd.date_range("2016-07-04", "2016-12-25", freq="h")
    ids = attack_ids(ts)
    assert [int((ids == i).sum()) for i, _, _ in ATTACKS] == [50, 24, 60, 94, 60, 94, 110]


def test_split_scale_labels_and_constant_channels(raw):
    d = prepare_batadal(raw)
    assert d["features"] == ["L_T1"] and d["dropped_constant"] == ["F_PU3"]
    assert [len(d[k]) for k in ("train", "val", "attack")] == [170, 30, 48]
    assert d["train"].max() == 1 and d["val"].min() > 1          # fitted on train only
    assert d["attack_labels"].tolist() == [0] * 23 + [1] * 25    # attack 1 starts 13/09 23:00
    assert d["constant_attack"].max() == 5                       # kept for the constant rule
    w = make_segment_windows(d["train"], d["train_segments"], window=WINDOW, stride=TRAIN_STRIDE)
    assert w.shape == (147, 24, 1)


def test_gap_is_rejected(tmp_path):
    write(tmp_path / "x.csv", "2014-01-06", 10, 1.0, 0.0)
    lines = (tmp_path / "x.csv").read_text().splitlines()
    del lines[4]
    (tmp_path / "x.csv").write_text("\n".join(lines))
    with pytest.raises(ValueError, match="one per hour"):
        load_batadal(tmp_path / "x.csv")
