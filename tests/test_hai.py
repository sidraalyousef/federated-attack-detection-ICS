import numpy as np
import pandas as pd
import pytest

from src.data_loaders.hai import (
    SegmentWindows,
    add_differences_hai,
    check_continuous,
    make_segment_windows,
    prepare_hai,
    segment_bounds,
    segment_scores_to_points,
    select_test,
    split_normal_segments,
)


def _frame(start, n, segment=None, label=None):
    df = pd.DataFrame({"timestamp": pd.date_range(start, periods=n, freq="s")
                       .strftime("%Y-%m-%d %H:%M:%S")})
    if segment is not None:
        df["segment"] = segment
    df["A"] = np.arange(n, dtype=float)
    df["B"] = 7.0                      # constant everywhere -> dropped
    df["C"] = np.arange(n) % 3         # discrete
    if label is not None:
        df["label"] = label
    return df


@pytest.fixture
def raw_dir(tmp_path):
    train = pd.concat([_frame("2022-08-01", 200, 1), _frame("2022-08-05", 100, 2)])
    train.to_csv(tmp_path / "train.csv", index=False)
    y = np.zeros(80, int); y[40:50] = 1
    _frame("2022-08-03", 80, label=y).to_csv(tmp_path / "test1.csv", index=False)
    _frame("2022-08-07", 60, label=np.zeros(60, int)).to_csv(tmp_path / "test2.csv", index=False)
    return tmp_path


def test_segment_bounds():
    assert segment_bounds([1, 1, 2, 2, 2, 3]) == [(0, 2), (2, 5), (5, 6)]


def test_check_continuous_catches_gap():
    ts = pd.to_datetime(["2022-01-01 00:00:00", "2022-01-01 00:00:01", "2022-01-01 00:00:05"])
    with pytest.raises(ValueError):
        check_continuous(ts, [1, 1, 1])
    check_continuous(ts, [1, 1, 2])    # the gap is a segment boundary: fine


def test_val_is_tail_of_each_segment():
    df = pd.concat([_frame("2022-08-01", 100, 1), _frame("2022-08-05", 40, 2)], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    tr, va = split_normal_segments(df, val_frac=0.25)
    assert len(tr) == 75 + 30 and len(va) == 25 + 10
    assert va["A"].tolist()[:25] == list(range(75, 100))


def test_prepare_hai(raw_dir):
    d = prepare_hai(raw_dir, val_frac=0.2)
    assert d["features"] == ["A", "C"] and d["dropped"] == ["B"]
    assert d["train"].shape == (160 + 80, 2) and d["val"].shape == (40 + 20, 2)
    assert d["train"][:, 0].min() == 0 and d["train"][:, 0].max() == 1   # scaled on train
    assert d["attack"].shape == (140, 2) and d["attack_labels"].sum() == 10
    assert list(np.unique(d["attack_segments"])) == [1, 2]
    t1 = select_test(d, "test1")
    assert len(t1["attack"]) == 80 and t1["attack_labels"].sum() == 10


def test_windows_never_cross_segments():
    x = np.arange(25, dtype=np.float32).reshape(-1, 1)
    seg = np.array([1] * 10 + [2] * 15)
    w = make_segment_windows(x, seg, window=5, stride=1)
    assert isinstance(w, SegmentWindows)
    assert len(w) == 6 + 11 and w.shape == (17, 5, 1)
    batch = w[np.arange(len(w))]
    assert (np.diff(batch[:, :, 0], axis=1) == 1).all()       # no jump inside any window
    assert w[0].tolist() == [[0], [1], [2], [3], [4]] and w[6][0, 0] == 10
    assert w[2:4].shape == (2, 5, 1)


def test_stride_restarts_per_segment():
    seg = np.array([1] * 23 + [2] * 30)
    w = make_segment_windows(np.zeros((53, 1)), seg, window=5, stride=10)
    assert w.starts.tolist() == [0, 10, 23, 33, 43]


def test_scores_to_points():
    seg = np.array([1] * 6 + [2] * 6)
    w = make_segment_windows(np.zeros((12, 1)), seg, window=3, stride=1)
    pts = segment_scores_to_points(np.arange(len(w)), w)
    assert np.isnan(pts[[0, 1, 6, 7]]).all() and pts[2] == 0 and pts[8] == 4


def test_differences_reset_at_segment_start(raw_dir):
    d = add_differences_hai(prepare_hai(raw_dir, val_frac=0.2), lag=2, only=["A"])
    assert d["features"] == ["A", "C", "d2_A"]
    diff = d["train"][:, 2]
    start2 = int(np.flatnonzero(d["train_segments"] == 2)[0])
    assert diff[start2] == 0 and diff[start2 + 1] == 0 and diff[start2 + 2] > 0


def test_constant_in_train_is_dropped_even_if_test_varies(tmp_path):
    train = pd.concat([_frame("2022-08-01", 200, 1), _frame("2022-08-05", 100, 2)])
    train["E"] = 0.0                                   # never changes in normal data
    train.to_csv(tmp_path / "train.csv", index=False)
    y = np.zeros(80, int); y[40:50] = 1
    t1 = _frame("2022-08-03", 80, label=y)
    t1["E"] = np.where(y == 1, 1.0, 0.0)               # changes only during the attack
    t1.to_csv(tmp_path / "test1.csv", index=False)
    t2 = _frame("2022-08-07", 60, label=np.zeros(60, int))
    t2["E"] = 0.0
    t2.to_csv(tmp_path / "test2.csv", index=False)
    d = prepare_hai(tmp_path, val_frac=0.2)
    assert "E" in d["dropped"] and "E" not in d["features"]
    assert d["features"] == ["A", "C"]
