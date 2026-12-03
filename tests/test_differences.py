"""Rate-of-change channels for diffc_psb (src.data_loaders.differences)."""
import numpy as np
import pytest

from src.data_loaders.channel_kinds import DIFF_SETS, diff_channels
from src.data_loaders.differences import add_differences, differences


def _d():
    rng = np.random.default_rng(0)
    feats = ["LIT101", "MV101", "FIT101", "AIT201"]
    return {"train": rng.random((200, 4)).astype(np.float32),
            "val": rng.random((80, 4)).astype(np.float32),
            "attack": rng.random((120, 4)).astype(np.float32), "features": feats}


def test_differences_are_past_only():
    x = np.arange(20, dtype=float)[:, None]
    d = differences(x, 5)
    assert (d[:5] == 0).all() and (d[5:] == 5).all()
    x2 = x.copy(); x2[-1] = 1000                  # changing the future never changes the past
    np.testing.assert_array_equal(differences(x2, 5)[:-1], d[:-1])
    with pytest.raises(ValueError):
        differences(x, 0)


def test_add_differences_only_continuous_and_train_scaling():
    d = _d()
    only = diff_channels(d["features"], DIFF_SETS["S2"])
    assert only == ["LIT101", "FIT101"]          # no actuator, no analyser
    out = add_differences(d, 10, only=only)
    assert out["features"] == d["features"] + ["d10_LIT101", "d10_FIT101"]
    for k in ("train", "val", "attack"):
        assert out[k].shape == (len(d[k]), 6)
        np.testing.assert_array_equal(out[k][:, :4], d[k])        # raw sensors kept as they are
        assert (out[k][:10, 4:] == 0).all()                         # computed inside each file
    assert np.abs(out["train"][:, 4:]).max() == pytest.approx(1.0)  # scaled on train only
    raw = differences(d["attack"][:, [0, 2]], 10) / out["diff_scale"]
    np.testing.assert_allclose(out["attack"][:, 4:], raw, rtol=1e-6)
    with pytest.raises(ValueError):
        add_differences(d, 10, only=["XYZ999"])
