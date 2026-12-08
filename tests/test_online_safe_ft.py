"""Safer online fine-tuning (``stream_scores(..., safe_ft=...)``).

Most tests replace the model scoring with a stub so each window's score is set by
hand: channel 0 of a window's first second is its score (threshold fixed at 1.0),
channel 1 is its global start second. ``train_ae`` is replaced by a recorder.
"""
import numpy as np
import pytest
import torch

from src.data_loaders.preprocessing import make_windows
from src.models import ConvAE
from src.models import online
from src.models.online import SAFE_FT, stream_scores

W = 4
H = 6 * 3_600            # block length (default update_every)
G = SAFE_FT["guard_s"]   # 1800


def series_from(scores, t0=0):
    """A 2-channel series whose window i has score ``scores[i]`` and time ``t0 + i``."""
    n = len(scores)
    x = np.zeros((n + W - 1, 2), dtype=np.float32)
    x[:n, 0] = scores
    x[:, 1] = t0 + np.arange(n + W - 1)
    return x


@pytest.fixture
def stub(monkeypatch):
    batches = []
    monkeypatch.setattr(online, "sensor_errors", lambda model, w, device=None: np.asarray(w[:, 0, :], float))
    monkeypatch.setattr(online, "per_sensor_ratios", lambda e, h, tw, bars=None: e[:, :1])
    monkeypatch.setattr(online, "threshold_from_normal", lambda v, q=99.0: 1.0)

    def fake_train(model, batch, **kw):
        t = batch[:, 0, 1]
        batches.append(np.sort(t[t >= 0]).astype(np.int64))     # replay windows have time -1
    monkeypatch.setattr(online, "train_ae", fake_train)
    return batches


def run(series, safe_ft):
    train_w = np.full((5_000, W, 2), -1.0, dtype=np.float32)
    return stream_scores(None, series, np.ones((50, 2)), train_windows=train_w, window=W,
                         bar_strength=0.0, device="cpu", verbose=False, safe_ft=safe_ft)


def test_none_is_bit_identical_to_plain_path():
    """Guards switched off must give the plain fine-tuning exactly (scores, logs, weights);
    the ``None`` path is the old code untouched."""
    F, Wr = 4, 12
    rng = np.random.default_rng(3)
    series = [rng.random((900, F)).astype(np.float32), rng.random((700, F)).astype(np.float32)]
    train_w = make_windows(rng.random((2000, F)).astype(np.float32), Wr, 10)
    val = rng.random((800, F)) + 0.5
    outs, nets = [], []
    for sf in (None, {"margin": 1.0, "guard_s": -1, "max_alarm_rate": 1.0}):
        torch.manual_seed(0)
        net = ConvAE(F, Wr)
        outs.append(stream_scores(net, series, val, train_windows=train_w, window=Wr,
                                  threshold_window=400, update_every=300, min_update=5,
                                  finetune_stride=1, device="cpu", verbose=False, safe_ft=sf))
        nets.append(net)
    a, b = outs
    assert any(u["updated"] for u in a["updates"])
    for x, y in zip(a["scores"], b["scores"]):
        np.testing.assert_array_equal(x, y)
    assert [u["n_finetune"] for u in a["updates"]] == [u["n_finetune"] for u in b["updates"]]
    for p, q in zip(nets[0].state_dict().values(), nets[1].state_dict().values()):
        assert torch.equal(p, q)
    assert "ft_windows" not in a and "n_margin" not in a["updates"][0]


def test_margin_excludes_near_alarm_windows(stub):
    s = np.full(2 * H, 0.5)
    s[1_000:3_000] = 0.9                       # between 0.8x and 1.0x the alarm level
    s[5_000:5_010] = 0.8                       # exactly 0.8x is not a candidate either
    out = run([series_from(s)], {})
    used = out["ft_windows"][0]
    assert not np.any((used >= 1_000) & (used < 3_000))
    assert not np.any((used >= 5_000) & (used < 5_010))
    u = out["updates"][0]
    assert u["n_below"] == H and u["n_margin"] == H - 2_010
    plain = run([series_from(s)], None)          # plain FT learns them
    assert plain["updates"][0]["n_finetune"] == len(np.arange(H)[::10])


def test_alarm_guard_and_embargo(stub):
    s = np.full(2 * H, 0.5)
    s[10_000] = 2.0                            # alarm in block 1
    s[H + 100] = 2.0                           # alarm right after block 1 ends
    out = run([series_from(s)], {})
    u0, u1 = out["updates"][:2]
    assert u0["n_margin"] == H - 1
    assert u0["n_guard"] == H - 1 - 2 * G      # +-1800 s around the alarm dropped
    assert u0["n_held"] == G                   # block tail held back
    first, second = out["ft_windows"][:2]
    assert not np.any(np.abs(first - 10_000) <= G)
    assert first.max() < H - G                 # the tail was not used in update 1
    assert u1["n_carried"] == G
    # the held tail is re-checked: within 1800 s of the alarm at H+100 -> dropped
    tail = second[second < H]
    assert len(tail) and tail.min() == H - G and tail.max() < H + 100 - G
    assert not np.any(np.abs(second - (H + 100)) <= G)


def test_block_with_many_alarms_is_skipped(stub):
    s = np.full(3 * H, 0.5)
    s[100: 100 + int(0.06 * H)] = 2.0          # 6% of block 1 in alarm -> skip
    s[H + 100: H + 100 + int(0.04 * H)] = 2.0  # 4% of block 2 -> update
    out = run([series_from(s)], {})
    u = out["updates"]
    assert u[0]["skipped"] == "alarm_rate" and not u[0]["updated"]
    assert u[1]["skipped"] == "" and u[1]["updated"]
    assert u[1]["n_carried"] == 0              # a skipped block passes nothing on
    assert len(stub) == sum(r["updated"] for r in u)


def test_too_few_windows_gives_no_update(stub):
    s = np.full(H, 0.9)                        # no alarms, but above the margin
    s[:1_500] = 0.5                            # 150 windows after the stride, < 200
    out = run([series_from(s)], {})
    assert out["updates"][0]["n_finetune"] == 150
    assert out["updates"][0]["skipped"] == "too_few" and stub == []


def test_no_look_ahead(stub):
    rng = np.random.default_rng(0)
    s = rng.uniform(0.0, 0.95, 2 * H)
    s[rng.choice(H, 5, replace=False)] = 2.0
    s2 = s.copy()
    s2[H:] = rng.uniform(0.0, 3.0, H)          # different future, alarms right after H
    s2[H:H + 50] = 2.0
    a, b = run([series_from(s)], {}), run([series_from(s2)], {})
    np.testing.assert_array_equal(a["ft_windows"][0], b["ft_windows"][0])
    np.testing.assert_array_equal(stub[0], stub[len(a["ft_windows"])])
    assert a["updates"][0] == b["updates"][0]


def test_embargo_carries_into_next_series(stub):
    s1, s2 = np.full(H, 0.5), np.full(H, 0.5)
    x1 = series_from(s1)
    x2 = series_from(s2, t0=len(x1))
    out = run([x1, x2], {})
    assert out["updates"][1]["n_carried"] == G
    tail = out["ft_windows"][1]
    assert np.any((tail >= H - G) & (tail < H))
