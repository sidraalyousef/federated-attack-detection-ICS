import copy

import numpy as np
import pytest

from src.data_loaders.preprocessing import make_windows
from src.eval import transient as tr
from src.eval.adaptive import (fit_sensor_bars, per_sensor_dynamic_scores, per_sensor_ratios,
                               rolling_median)
from src.eval.metrics import threshold_from_normal
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

F, W = 4, 20


# ---------------------------------------------------------------- per_sensor_ratios
def test_ratios_accept_per_second_bars():
    rng = np.random.default_rng(0)
    hist, e = rng.random((500, 3)) + 0.5, rng.random((50, 3)) + 0.5
    plain = per_sensor_ratios(e, hist, window=400)
    bars = 1.0 + rng.random((50, 3))
    np.testing.assert_allclose(per_sensor_ratios(e, hist, window=400, bars=bars), plain / bars)
    one = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(per_sensor_ratios(e, hist, window=400, bars=np.tile(one, (50, 1))),
                               per_sensor_ratios(e, hist, window=400, bars=one))


# ---------------------------------------------------------------- building blocks
def test_after_events():
    m = tr.after_events([2, -3, 9], 12, 3)
    np.testing.assert_array_equal(np.flatnonzero(m), [2, 3, 4, 9, 10, 11])
    assert not tr.after_events([], 5, 3).any()


def test_series_events_keeps_lookback():
    ev = tr.series_events({"a": np.array([5, 95, 120, 300])}, start=100, end=200, lookback=10)
    np.testing.assert_array_equal(ev["a"], [-5, 20])


def synthetic_val(n=20_000, seed=0):
    """Channel 0 jumps for 40 s after each switch of 'a' (rare: 4% of seconds); channel 1
    does not; 'b' switches only 3 times."""
    rng = np.random.default_rng(seed)
    r = 1.0 + 0.1 * rng.random((n, 2))
    ev_a = np.arange(300, n - 200, 1_000)
    for e in ev_a:
        r[e:e + 40, 0] += 2.0
    return r, {"a": ev_a, "b": np.array([1000, 3000, 5000])}


def test_learn_links_and_mask():
    r, ev = synthetic_val()
    links, tab = tr.learn_links(r, ev, h=120, lift=1.5, min_events=5)
    assert set(links) == {"a"} and set(links["a"]) == {0}
    assert tab.loc["a", 0] >= 1.5 > tab.loc["a", 1]
    mask = tr.transient_mask(ev, links, len(r), 2, window=W, h=120)
    assert not mask[:, 1].any()
    e = ev["a"][0]
    assert mask[e, 0] and mask[e + W + 119, 0] and not mask[e + W + 120, 0] and not mask[e - 1, 0]


def test_bars_clamped_and_fallback():
    rng = np.random.default_rng(0)
    r = 1.0 + rng.random((2_000, 3))
    mask = np.zeros_like(r, dtype=bool)
    mask[:500, 0] = True; r[:500, 0] *= 3          # channel 0: looser when transient
    mask[:500, 1] = True; r[:500, 1] *= 0.2        # channel 1: calmer when transient -> clamped
    mask[:100, 2] = True                            # channel 2: too few seconds -> fallback
    steady, trans, used = tr.fit_transient_bars(r, mask, strength=0.25, min_seconds=300)
    assert used.tolist() == [True, True, False]
    assert trans[0] > steady[0]
    assert trans[1] == steady[1]
    plain = np.nanpercentile(r[:, 2], 99) ** 0.25
    assert steady[2] == trans[2] == pytest.approx(plain)
    assert np.all(trans >= steady)


def test_fallback_bars_equal_psb_bars():
    rng = np.random.default_rng(3)
    e = rng.random((1_500, F)) + 0.5
    r = tr.normal_ratios(e, 400)
    steady, trans, used = tr.fit_transient_bars(r, np.zeros_like(r, bool), 0.25)
    assert not used.any()
    np.testing.assert_array_equal(steady, fit_sensor_bars(e, 400, 99.0, strength=0.25))
    np.testing.assert_array_equal(trans, steady)


# ---------------------------------------------------------------- stream_scores
def _setup(seed=1, n_val=800):
    rng = np.random.default_rng(seed)
    series = [rng.random((900, F)).astype(np.float32), rng.random((700, F)).astype(np.float32)]
    train_w = make_windows(rng.random((2000, F)).astype(np.float32), W, 10)
    val = np.full((n_val, F), np.nan)
    val[W - 1:] = rng.random((n_val - W + 1, F)) + 0.5
    return series, train_w, val


KW = dict(window=W, threshold_window=400, update_every=300, min_update=5, finetune_stride=1,
          device="cpu", verbose=False)


def test_none_matches_reference_psb():
    """transient=None is exactly the plain psb rule (computed here by hand)."""
    series, train_w, val = _setup()
    net = ConvAE(F, W)
    out = stream_scores(copy.deepcopy(net), series, val, finetune=False, **KW)
    hist = val[~np.isnan(val).all(axis=1)]
    bars = fit_sensor_bars(hist, 400, 99.0, strength=0.25)
    factor = threshold_from_normal(per_sensor_dynamic_scores(hist, None, 400, bars=bars), q=99.0)
    assert out["factor"] == factor
    for x, s in zip(series, out["scores"]):
        e = sensor_errors(net, make_windows(x, W, 1), device="cpu")
        ref = np.empty(len(e))
        for a in range(0, len(e), 300):
            b = min(a + 300, len(e))
            ref[a:b] = per_sensor_dynamic_scores(e[a:b], hist, 400, bars=bars)
            hist = np.vstack([hist, e[a:b]])[-400:]
        np.testing.assert_array_equal(s, ref)


@pytest.mark.parametrize("finetune", [False, True])
def test_transient_without_links_is_bit_identical(finetune):
    series, train_w, val = _setup()
    net = ConvAE(F, W)
    base = stream_scores(copy.deepcopy(net), series, val, train_windows=train_w,
                         finetune=finetune, seed=0, **KW)
    no_events = {"val_events": {"a": np.array([], np.int64)},
                 "events": [{"a": np.array([], np.int64)}, {"a": np.array([], np.int64)}]}
    tb = stream_scores(copy.deepcopy(net), series, val, train_windows=train_w,
                       finetune=finetune, seed=0, transient=no_events, **KW)
    assert tb["factor"] == base["factor"]
    for a, b in zip(base["scores"], tb["scores"]):
        np.testing.assert_array_equal(a, b)
    assert tb["transient"]["links"] == {}


def test_transient_loosens_only_linked_channel():
    series, train_w, val = _setup(n_val=3_000)
    net = ConvAE(F, W)
    # make channel 0's validation error jump for 10 s after each switch of 'a'
    ev = np.arange(100, 2_900, 250)
    for e in ev:
        val[e:e + 10, 0] *= 4.0
    tinput = {"val_events": {"a": ev}, "events": [{"a": np.array([200])}, {"a": np.array([-25])}],
              "params": {"min_seconds": 50, "h": 30}}
    out = stream_scores(copy.deepcopy(net), series, val, finetune=False, transient=tinput,
                        return_top=True, **KW)
    t = out["transient"]
    assert 0 in t["links"].get("a", {})
    assert t["used"][0] and t["bar_trans"][0] > t["bar_steady"][0]
    m0 = t["masks"][0]
    assert m0.shape == (900 - W + 1, F)
    assert m0[200 - W + 1, 0] and not m0[200 - W, 0]            # window ending at 200 is the first
    assert m0[:, [c for c in range(F) if c not in t["links"]["a"]]].sum() == 0
    assert t["masks"][1][0, 0]                                  # switch 25 s before series 2: window ending at 19 is within W + h = 50 s
    assert len(out["top"]) == 2 and out["top"][0].min() >= 0
