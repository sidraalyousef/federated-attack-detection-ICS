import numpy as np
import pytest

from src.data_loaders.differences import add_differences, differences
from src.data_loaders.channel_kinds import DIFF_SETS, channel_kind, diff_channels, tag_prefix

SWAT43 = ["FIT101", "LIT101", "MV101", "P101", "P102", "AIT201", "AIT202", "AIT203", "FIT201",
          "MV201", "P203", "P204", "P205", "P206", "DPIT301", "FIT301", "LIT301", "MV301", "MV302",
          "MV303", "MV304", "P301", "P302", "AIT401", "AIT402", "FIT401", "LIT401", "P402", "UV401",
          "AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504", "P501",
          "PIT501", "PIT502", "PIT503", "FIT601", "P602"]


def test_prefixes():
    assert tag_prefix("DPIT301") == "DPIT"
    assert tag_prefix("P101") == "P"
    assert tag_prefix("PIT501") == "PIT"
    assert tag_prefix("d10_FIT101") == ""


def test_every_swat_feature_gets_exactly_one_known_class():
    kinds = [channel_kind(f) for f in SWAT43]
    assert "other" not in kinds
    assert kinds.count("continuous") == 16
    assert kinds.count("actuator") == 18
    assert kinds.count("analyser") == 9
    assert channel_kind("XYZ9") == "other"


def test_actuators_and_analysers_never_get_a_difference():
    for prefixes in (*DIFF_SETS.values(), ("MV", "P", "UV", "AIT", "LIT")):
        for f in diff_channels(SWAT43 + ["XYZ9"], prefixes):
            assert channel_kind(f) == "continuous"
    s1, s2 = diff_channels(SWAT43, DIFF_SETS["S1"]), diff_channels(SWAT43, DIFF_SETS["S2"])
    assert len(s1) == 16 and len(s2) == 12
    assert set(s2) < set(s1)
    assert all(tag_prefix(f) in ("LIT", "FIT") for f in s2)


def _fake(rng, feats):
    f = len(feats)
    return {"train": rng.random((300, f)).astype(np.float32),
            "val": rng.random((120, f)).astype(np.float32),
            "attack": rng.random((200, f)).astype(np.float32), "features": feats}


@pytest.mark.parametrize("which", ["S1", "S2"])
def test_add_differences_only_shape_and_values(which):
    rng = np.random.default_rng(3)
    d = _fake(rng, SWAT43)
    only = diff_channels(SWAT43, DIFF_SETS[which])
    out = add_differences(d, 10, only=only)
    for k in ("train", "val", "attack"):
        assert out[k].shape == (len(d[k]), 43 + len(only))
        np.testing.assert_array_equal(out[k][:, :43], d[k])          # all 43 raw sensors kept
    cols = [SWAT43.index(f) for f in only]
    full = add_differences(d, 10)                                     # same numbers as the full version
    np.testing.assert_allclose(out["attack"][:, 43:], full["attack"][:, [43 + c for c in cols]])
    assert out["features"][43:] == [f"d10_{f}" for f in only]
    np.testing.assert_allclose(out["diff_scale"],
                               np.abs(differences(d["train"][:, cols], 10)).max(axis=0))
    with pytest.raises(ValueError):
        add_differences(d, 10, only=["NOPE1"])
