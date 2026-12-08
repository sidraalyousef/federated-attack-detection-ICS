"""--diff-rule in experiments.conv_ae_diffc_fedavg: which difference channels the model gets."""
import sys

import numpy as np
import pytest

pytest.importorskip("flwr")

from experiments import conv_ae_diffc_fedavg as fed  # noqa: E402
from experiments.conv_ae_winners import data_for  # noqa: E402
from src.data_loaders.channel_kinds import DIFF_SETS, diff_channels  # noqa: E402
from src.data_loaders.channel_profile import diff_rule_channels, frame  # noqa: E402
from src.data_loaders.differences import LAG, add_differences  # noqa: E402
from src.models import ConvAE  # noqa: E402


def _d0(n=600, seed=0):
    """SWaT-like names. AIT201 is continuous but an analyser by name, so S2 skips it and
    D1 (kinds inferred from the data) takes it; MV101 is discrete."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)

    def split(k):
        x = np.column_stack([0.5 + 0.4 * np.sin((t + k) / 20),      # LIT101
                             (np.sin((t + k) / 40) > 0).astype(float),  # MV101
                             0.5 + 0.4 * np.cos((t + k) / 15),       # FIT101
                             0.5 + 0.3 * np.sin((t + k) / 10)])      # AIT201
        x[:, [0, 2, 3]] += 1e-3 * rng.standard_normal((n, 3))         # noise on continuous only
        return x.astype(np.float32)

    return {"features": ["LIT101", "MV101", "FIT101", "AIT201"],
            "train": split(0), "val": split(7), "attack": split(13)}


def _diff_names(d):
    return [f for f in d["features"] if f.startswith(f"d{LAG}_")]


def test_default_is_s2_and_unchanged(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert fed.parse_args().diff_rule == "S2"
    d0 = _d0()
    old = add_differences(d0, LAG, only=diff_channels(d0["features"], DIFF_SETS["S2"]))
    new = data_for("diffc", d0, rule="S2")
    assert new["features"] == old["features"]
    assert _diff_names(new) == ["d10_LIT101", "d10_FIT101"]
    for k in ("train", "val", "attack"):
        np.testing.assert_array_equal(new[k], old[k])
    assert fed.run_name(5) == "FedAvg diffc_psb SWA time-5"     # old run name kept


def test_d1_uses_channel_profile(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--diff-rule", "D1"])
    assert fed.parse_args().diff_rule == "D1"
    d0 = _d0()
    want = diff_rule_channels(frame(d0, "train"), "D1")
    assert "AIT201" in want and "MV101" not in want
    d = data_for("diffc", d0, rule="D1")
    assert _diff_names(d) == [f"d{LAG}_{c}" for c in want]
    assert d["train"].shape[1] == 4 + len(want)
    assert "D1" in fed.run_name(5, "D1")


def test_model_size_follows_data():
    d = data_for("diffc", _d0(), rule="D1")
    net = ConvAE(n_features=d["train"].shape[1], window=60)
    assert net.n_features == d["train"].shape[1] != 6       # not the S2 count


def test_bad_rule_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--diff-rule", "S1"])
    with pytest.raises(SystemExit):
        fed.parse_args()
