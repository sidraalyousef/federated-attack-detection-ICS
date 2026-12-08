import numpy as np
import pandas as pd
import pytest

from src.data_loaders.channel_profile import (diff_rule_channels, infer_kinds, n_distinct,
                                              responsiveness, switch_events)


def synthetic(n=2_000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pd.DataFrame({
        "onoff": (np.sin(t / 50) > 0).astype(float),
        "three": np.repeat([0.0, 0.5, 1.0, 0.5], n // 4),
        "const": np.full(n, 0.3),
        "sine": 0.5 + 0.5 * np.sin(t / 15) + 1e-3 * rng.standard_normal(n),
        "ramp": np.linspace(0, 1, n),
    })


def test_kinds():
    k = infer_kinds(synthetic())
    assert k == {"onoff": "discrete", "three": "discrete", "const": "constant",
                 "sine": "continuous", "ramp": "continuous"}


def test_ramp_less_responsive_than_sine():
    r = responsiveness(synthetic())
    assert set(r) == {"sine", "ramp"}
    assert r["ramp"] < r["sine"]
    assert r["ramp"] < 0.05 <= r["sine"]


def test_diff_rules():
    df = synthetic()
    assert diff_rule_channels(df, "D1") == ["sine", "ramp"]
    assert diff_rule_channels(df, "D2") == ["sine"]
    with pytest.raises(ValueError):
        diff_rule_channels(df, "S2")


def test_switch_events_exact():
    df = pd.DataFrame({"a": [0, 0, 1, 1, 1, 0, 2, 2], "b": [1, 1, 1, 1, 1, 1, 1, 1]}, dtype=float)
    ev = switch_events(df, ["a", "b"])
    np.testing.assert_array_equal(ev["a"], [2, 5, 6])
    assert ev["b"].size == 0


def test_float_noise_is_not_a_value_or_a_switch():
    rng = np.random.default_rng(1)
    x = np.repeat([0.0, 1.0], 500) + 1e-9 * rng.standard_normal(1_000)
    df = pd.DataFrame({"a": x})
    assert n_distinct(x) == 2
    assert infer_kinds(df)["a"] == "discrete"
    np.testing.assert_array_equal(switch_events(df, ["a"])["a"], [500])
