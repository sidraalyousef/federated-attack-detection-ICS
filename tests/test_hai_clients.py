import numpy as np
import pytest

from src.data_loaders.hai_clients import HAI_SPLITS, split_hai_clients


def _d(labels=None):
    """Tiny prepare_hai-like dict: 4 training segments, test1 (20 rows), test2 (31 rows)."""
    train_seg = np.repeat([1, 2, 3, 4], [30, 40, 20, 25]).astype(np.int8)
    val_seg = np.repeat([1, 2, 3, 4], [5, 7, 3, 4]).astype(np.int8)
    att_seg = np.repeat([1, 2], [20, 31]).astype(np.int8)
    n_tr, n_va, n_at = len(train_seg), len(val_seg), len(att_seg)
    if labels is None:
        labels = np.zeros(n_at, np.int8)
        labels[[5, 6, 25, 40, 41]] = 1
    return {
        "train": np.arange(n_tr, dtype=np.float32)[:, None],
        "val": np.arange(n_va, dtype=np.float32)[:, None],
        "attack": np.arange(n_at, dtype=np.float32)[:, None],
        "attack_labels": labels,
        "train_timestamps": np.arange(n_tr), "val_timestamps": np.arange(n_va),
        "attack_timestamps": np.arange(n_at),
        "train_segments": train_seg, "val_segments": val_seg, "attack_segments": att_seg,
        "test_names": ["test1", "test2"],
    }


def test_four_clients_one_segment_each():
    d = _d()
    cl = split_hai_clients(d)
    assert [c["name"] for c in cl] == ["H1", "H2", "H3", "H4"]
    assert [c["test_name"] for c in cl] == ["test1", "test2", "test2", "test2"]
    assert [len(c["train"]) for c in cl] == [30, 40, 20, 25]
    assert [len(c["val"]) for c in cl] == [5, 7, 3, 4]
    for c in cl:  # contiguous rows: no gap or jump inside any client
        for k in ("train", "val", "attack"):
            assert (np.diff(c[k][:, 0]) == 1).all()
    assert cl[0]["attack_rows"] == (0, 20)
    joined = np.concatenate([c["attack"] for c in cl[1:]])
    assert np.array_equal(joined, d["attack"][20:])                 # H2-H4 rebuild test2
    assert [len(c["attack"]) for c in cl[1:]] == [11, 10, 10]       # np.array_split sizes
    assert sorted(HAI_SPLITS["combined"]) == [c["name"] for c in cl]


def test_split_does_not_use_labels():
    rows = [c["attack_rows"] for c in split_hai_clients(_d())]
    n = len(_d()["attack_labels"])
    for y in (np.ones(n, np.int8), np.zeros(n, np.int8)):
        assert [c["attack_rows"] for c in split_hai_clients(_d(y))] == rows


def test_rejects_unexpected_segments():
    d = _d()
    d["train_segments"] = np.where(d["train_segments"] == 4, 3, d["train_segments"])
    with pytest.raises(ValueError):
        split_hai_clients(d)
