"""psb scoring (src.eval.adaptive) and the streaming loop (src.models.online)."""
import numpy as np
import pytest

from src.data_loaders.preprocessing import make_windows
from src.eval.adaptive import (
    fit_sensor_bars,
    per_sensor_dynamic_scores,
    per_sensor_ratios,
    ratio_to_threshold,
    rolling_median,
)
from src.models import ConvAE, score_windows, sensor_errors
from src.models.online import stream_scores

F, W = 4, 12


def test_rolling_median_is_past_only():
    x = np.r_[np.ones(50), 100 * np.ones(5)]
    m = rolling_median(x, None, window=20, min_periods=5)
    assert np.isnan(m[:5]).all()
    assert m[50] == 1.0                      # the jump at t=50 is not in its own median


def test_rolling_median_2d_matches_columns():
    rng = np.random.default_rng(2)
    x, h = rng.random((300, 3)), rng.random((50, 3))
    m2 = rolling_median(x, h, window=40, min_periods=5)
    for j in range(3):
        np.testing.assert_allclose(m2[:, j], rolling_median(x[:, j], h[:, j], 40, 5))


def test_ratio_to_threshold():
    r = ratio_to_threshold([1.0, 4.0, np.nan], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(r[:2], [0.5, 2.0])
    assert np.isnan(r[2])


def test_sensor_errors_average_to_window_mse():
    rng = np.random.default_rng(0)
    w = make_windows(rng.random((300, F)).astype(np.float32), W, 1)
    m = ConvAE(F, W)
    e = sensor_errors(m, w, batch_size=50, device="cpu")
    assert e.shape == (len(w), F)
    np.testing.assert_allclose(e.mean(1), score_windows(m, w, device="cpu"), rtol=1e-4)


def test_score_is_max_of_ratios():
    rng = np.random.default_rng(5)
    e, h = rng.random((200, 3)) + 0.5, rng.random((100, 3)) + 0.5
    r = per_sensor_ratios(e, h, window=80, min_periods=10)
    s = per_sensor_dynamic_scores(e, h, window=80, min_periods=10)
    np.testing.assert_allclose(s, np.nanmax(r, axis=1))


def test_per_sensor_drift_does_not_mask_other_sensors():
    n = 3000
    e = np.ones((n, 3))
    e[:1000, 0] = np.linspace(1, 100, 1000)   # sensor 0 drifts to 100x, then stays there
    e[1000:, 0] = 100.0
    e[2500:2510, 1] = 5.0                     # later, sensor 1 jumps 5x for 10 s
    s = per_sensor_dynamic_scores(e, np.ones((300, 3)), window=300, min_periods=10)
    assert s[1500:2500].max() < 1.1           # once the drift has settled: no alarm
    assert s[2500:2510].min() > 4.5           # the jump stands out clearly
    shared = e.mean(1)                        # one shared score: the jump is masked
    assert shared[2500] / np.median(shared[2200:2500]) < 1.1


def test_sensor_bars_tighten_quiet_sensors():
    rng = np.random.default_rng(4)
    e = np.ones((3000, 2))
    e[:, 0] += rng.normal(0, 0.5, 3000).clip(-0.9)       # noisy sensor
    e[:, 1] += rng.normal(0, 0.01, 3000)                  # quiet sensor
    bars = fit_sensor_bars(e, window=500, min_periods=10)
    assert bars[0] > bars[1] > 1.0
    np.testing.assert_allclose(fit_sensor_bars(e, window=500, min_periods=10, strength=0.0), 1.0)
    np.testing.assert_allclose(fit_sensor_bars(e, window=500, min_periods=10, strength=0.5),
                               np.sqrt(bars))
    with pytest.raises(ValueError):
        fit_sensor_bars(e, strength=2.0)


@pytest.mark.parametrize("finetune", [False, True])
def test_stream_scores_shapes_and_no_side_effects(finetune):
    rng = np.random.default_rng(1)
    series = [rng.random((900, F)).astype(np.float32), rng.random((700, F)).astype(np.float32)]
    before = [s.copy() for s in series]
    train_w = make_windows(rng.random((2000, F)).astype(np.float32), W, 10)
    out = stream_scores(ConvAE(F, W), series, val_points=rng.random((800, F)) + 0.5,
                        train_windows=train_w, finetune=finetune, window=W, threshold_window=400,
                        update_every=300, min_update=5, finetune_stride=1, device="cpu",
                        verbose=False)
    assert [len(s) for s in out["scores"]] == [900 - W + 1, 700 - W + 1]
    assert all(np.all(t == out["factor"]) for t in out["thresholds"])
    assert len(out["updates"]) == 3 + 3          # 841 and 641 windows, blocks of 300
    assert np.nanpercentile(out["val_scores"], 99) == pytest.approx(out["factor"])
    if finetune:
        assert any(u["updated"] for u in out["updates"])
    for s, b in zip(series, before):
        np.testing.assert_array_equal(s, b)


def test_stream_input_checks():
    x = [np.zeros((100, F), np.float32)]
    with pytest.raises(ValueError):          # fine-tuning needs replay windows
        stream_scores(ConvAE(F, W), x, np.ones((800, F)), finetune=True)
    with pytest.raises(ValueError):          # validation errors must be per sensor
        stream_scores(ConvAE(F, W), x, np.ones(800), finetune=False)
