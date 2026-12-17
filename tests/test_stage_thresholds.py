"""Stage thresholds on top of the centralized model (``experiments.conv_ae_stage_thresholds``)."""
import sys

import numpy as np
import pandas as pd
import pytest
import torch

import experiments.conv_ae_stage_thresholds as st
from src.data_loaders.preprocessing import make_windows
from src.models import ConvAE
from src.models.online import stream_scores

F, W = 6, 12
GROUPS = {"S1": [0, 3], "S2": [1, 4, 5], "S3": [2]}
KW = {"window": W, "threshold_window": 400, "update_every": 300, "min_update": 5,
      "finetune_stride": 1, "device": "cpu"}


def _setup():
    rng = np.random.default_rng(3)
    x = rng.random((1500, F)).astype(np.float32)
    x[500:560, 1] += 3.0
    torch.manual_seed(0)
    return (ConvAE(F, W), x, rng.random((800, F)) + 0.5,
            make_windows(rng.random((2000, F)).astype(np.float32), W, 10))


def test_plant_gate_is_exactly_stream_scores():
    net, x, val, train_w = _setup()
    ref = stream_scores(net, [x], val, train_windows=train_w, verbose=False, seed=1, **KW)
    net2, *_ = _setup()
    out = st.stream_by_stage(net2, x, val, train_w, GROUPS, "plant", seed=1, **KW)
    assert any(u["updated"] for u in out["updates"])
    np.testing.assert_array_equal(out["scores"]["plant"], ref["scores"][0])
    assert st.stage_ratios(out, 99.0)[1]["plant"] == ref["factor"]
    for a, b in zip(net.state_dict().values(), net2.state_dict().values()):
        assert torch.equal(a, b)


def test_stage_scores_split_the_plant_score():
    net, x, val, train_w = _setup()
    out = st.stream_by_stage(net, x, val, train_w, GROUPS, "plant", seed=1, **KW)
    stages = np.array([out["scores"][k] for k in GROUPS])
    np.testing.assert_array_equal(stages.max(axis=0), out["scores"]["plant"])
    _, thr = st.stage_ratios(out, 99.0)
    assert all(thr[k] <= thr["plant"] for k in GROUPS)      # why stage alarms can only be more
    for k, c in GROUPS.items():
        assert set(np.unique(out["top"][k])) <= set(c)


def test_stage_gate_uses_no_more_windows_for_the_first_update():
    a = st.stream_by_stage(*_args(), "plant", seed=1, **KW)["updates"][0]["n_finetune"]
    b = st.stream_by_stage(*_args(), "stage", seed=1, **KW)["updates"][0]["n_finetune"]
    assert b <= a
    with pytest.raises(ValueError, match="gate"):
        st.stream_by_stage(*_args(), "other", **KW)


def _args():
    net, x, val, train_w = _setup()
    return net, x, val, train_w, GROUPS


def test_script_runs_end_to_end(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(2)
    feats = [f"{kind}{s}01" for s in range(1, 7) for kind in ("FIT", "LIT")]
    n, n_f = 4000, len(feats)
    y = np.zeros(n, int)
    attack = rng.random((n, n_f)).astype(np.float32)
    for a, b in ((300, 360), (1500, 1900), (3000, 3060)):
        y[a:b] = 1
        attack[a:b, 2:4] += 3.0
    d = {"features": feats, "train": rng.random((4000, n_f)).astype(np.float32),
         "val": rng.random((2000, n_f)).astype(np.float32), "attack": attack, "attack_labels": y,
         "train_timestamps": np.arange(4000), "val_timestamps": np.arange(2000),
         "attack_timestamps": np.arange(n)}
    monkeypatch.setattr(st, "prepare_swat", lambda raw: d)
    monkeypatch.setattr(st, "data_for", lambda model, d0, rule: d0)
    monkeypatch.setattr(st, "attack_bounds", lambda ts, k: [(0, 800), (800, 2400), (2400, 2700),
                                                            (2700, 2900), (2900, 4000)])
    torch.save(ConvAE(n_f, 60).state_dict(), tmp_path / "diffc_seed0.pt")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--weights-dir", str(tmp_path), "--out", str(out)])
    st.main()
    runs = pd.read_csv(out / "runs.csv")
    assert set(zip(runs.gate, runs.rule)) == {("plant", "plant"), ("plant", "stage p99"),
                                              ("plant", "stage sidak"), ("stage", "stage p99")}
    t = runs[(runs.gate == "plant") & (runs.split == "C2-C5 (test)")].set_index("rule")
    assert t.fpr["stage p99"] >= t.fpr["plant"] and t.fpr["stage p99"] >= t.fpr["stage sidak"]
    assert set(pd.read_csv(out / "stages.csv").stage) == {"S1", "S2", "S3+6", "S4", "S5"}
    assert (out / "scores_plant_seed0.npz").exists() and (out / "alarm_channels.csv").exists()
    assert "Each stage alone" in capsys.readouterr().out
