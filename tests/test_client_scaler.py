import json

import numpy as np
import pytest

from src.data_loaders.client_scaler import (
    apply_scaler,
    check_weights_scaler,
    scale_per_client,
    scaler_tag,
)
from src.data_loaders.clients import split_clients_by_stage
from src.data_loaders.differences import add_differences
from src.data_loaders.preprocessing import apply_minmax, fit_minmax

FEATURES = ["FIT101", "LIT201", "MV301", "LIT401", "AIT501", "FIT601"]
N, PARTS = 900, ("train", "val", "attack")


def _raw(seed=0):
    """Raw sensor values in very different units; MV301 never moves in the first third of train."""
    rng = np.random.default_rng(seed)
    unit = np.array([3.0, 800.0, 1.0, 500.0, 0.01, 2.0])
    raw = {k: (rng.random((N, 6)) + np.linspace(0, 2, N)[:, None]) * unit + 5 * unit for k in PARTS}
    raw["train"][:, 2] = np.where(np.arange(N) < N // 3, 1.0, 1.0 + 4 * (np.arange(N) % 2))
    return raw


def _prepared(raw, diffs=True):
    lo, rng = fit_minmax(raw["train"])
    d = {"features": list(FEATURES), "scaler": (lo, rng), "attack_labels": np.zeros(N, np.int8),
         **{k: apply_minmax(raw[k], lo, rng) for k in PARTS},
         **{f"{k}_timestamps": np.arange(N) for k in PARTS}}
    return add_differences(d, 10, only=["FIT101", "LIT201", "MV301"]) if diffs else d


def _time_clients(d, n=3):
    idx = np.array_split(np.arange(N), n)
    return [{"name": f"C{k}", **{p: d[p][i[0]:i[-1] + 1] for p in PARTS}}
            for k, i in enumerate(idx, start=1)]


def test_same_as_fitting_on_the_clients_raw_data():
    raw = _raw()
    clients = scale_per_client(_time_clients(_prepared(raw, diffs=False)), _prepared(raw, False))
    for c, i in zip(clients, np.array_split(np.arange(N), 3)):
        lo, rng = fit_minmax(raw["train"][i])                 # the client's own rows only
        np.testing.assert_allclose(c["scaler"][0], lo, rtol=1e-5)
        np.testing.assert_allclose(c["scaler"][1], rng, rtol=1e-5)
        for p in PARTS:
            np.testing.assert_allclose(c[p], apply_minmax(raw[p][i], lo, rng), atol=2e-5)


def test_difference_channels_use_the_clients_own_largest_change():
    raw = _raw()
    d = _prepared(raw)
    for c, i in zip(scale_per_client(_time_clients(d), d), np.array_split(np.arange(N), 3)):
        diff = np.zeros((N, 2))
        diff[10:] = raw["attack"][10:, :2] - raw["attack"][:-10, :2]
        tr = np.zeros((N, 2))
        tr[10:] = raw["train"][10:, :2] - raw["train"][:-10, :2]
        np.testing.assert_allclose(c["attack"][:, 6:8], diff[i] / np.abs(tr[i]).max(axis=0),
                                   atol=2e-5)


def test_sensor_that_never_moves_in_a_client_gets_range_one_in_its_own_unit():
    raw = _raw()
    raw["attack"][:, 2] = 1.0
    raw["attack"][100:200, 2] = 4.0                           # 3 units above its constant value
    d = _prepared(raw)
    c1 = scale_per_client(_time_clients(d), d)[0]
    assert c1["scaler"][1][2] == pytest.approx(1.0)
    assert np.all(c1["train"][:, 2] == 0)
    np.testing.assert_allclose(c1["attack"][100:200, 2], 3.0, atol=1e-5)
    np.testing.assert_allclose(c1["attack"][100:110, 8], 3.0, atol=1e-5)   # its difference
    assert all(np.isfinite(c1[p]).all() for p in PARTS)


def test_val_and_attack_do_not_influence_the_scaler_and_input_is_untouched():
    raw = _raw()
    d = _prepared(raw)
    clients = _time_clients(d)
    before = [c["train"].copy() for c in clients]
    a = scale_per_client(clients, d)
    for c in clients:
        c["val"], c["attack"] = c["val"] * 50, c["attack"] * 50
    b = scale_per_client(clients, d)
    for x, y, c, old in zip(a, b, clients, before):
        np.testing.assert_array_equal(x["train"], y["train"])
        np.testing.assert_array_equal(x["scaler"][1], y["scaler"][1])
        np.testing.assert_array_equal(c["train"], old)


def test_stage_split_is_bit_identical_to_the_global_scaler():
    d = _prepared(_raw())
    clients = split_clients_by_stage(d, groups=((1,), (2,), (3, 6), (4,), (5,)))
    for old, new in zip(clients, scale_per_client(clients, d)):
        assert new["name"] == old["name"] and new["features"] == old["features"]
        for p in PARTS:
            np.testing.assert_array_equal(new[p], old[p])


def test_apply_scaler_and_names():
    d = _prepared(_raw())
    clients = _time_clients(d)
    assert apply_scaler(clients, d, "global")[0]["train"] is clients[0]["train"]
    assert scaler_tag("global") == "" and scaler_tag("client") == " client-scaler"
    with pytest.raises(ValueError, match="scaler must be"):
        apply_scaler(clients, d, "local")
    with pytest.raises(ValueError, match="no 'scaler'"):
        scale_per_client(clients, {"features": FEATURES})


def test_weights_from_the_other_scaler_are_rejected(tmp_path):
    w = tmp_path / "global_swa.pt"
    check_weights_scaler(w, "client")                         # no config.json: nothing to check
    (tmp_path / "config.json").write_text(json.dumps({"config": {"seed": 0}}))
    check_weights_scaler(w, "global")                         # old run = global
    with pytest.raises(ValueError, match="--scaler global"):
        check_weights_scaler(w, "client")
