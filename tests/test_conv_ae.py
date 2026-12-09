import numpy as np
import pytest
import torch

from src.data_loaders.preprocessing import make_windows
from src.models import ConvAE, score_windows, train_ae

W, F = 60, 43


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, F)).astype(np.float32)


def test_output_has_input_shape():
    model = ConvAE(F, W)
    x = torch.rand(8, W, F)
    assert model(x).shape == (8, W, F)


def test_rejects_conv_layout():
    # (B, sensors, time) must not be passed: forward does the permute itself
    with pytest.raises(ValueError):
        ConvAE(F, W)(torch.rand(2, F, W))


def test_window_must_divide_by_4():
    with pytest.raises(ValueError):
        ConvAE(F, 62)


def test_scores_read_only_windows_one_per_window():
    x = _data()
    windows = make_windows(x, W, 1)
    assert not windows.flags.writeable
    s = score_windows(ConvAE(F, W), windows, batch_size=100, device="cpu")
    assert s.shape == (len(x) - W + 1,)
    assert np.isfinite(s).all() and (s >= 0).all()


def test_score_matches_manual_mse():
    model = ConvAE(F, W).eval()
    windows = make_windows(_data(200), W, 1)
    s = score_windows(model, windows, batch_size=7, device="cpu")
    with torch.no_grad():
        x = torch.tensor(windows[:5])
        manual = ((model(x) - x) ** 2).mean(dim=(1, 2)).numpy()
    np.testing.assert_allclose(s[:5], manual, rtol=1e-5)


def test_training_lowers_loss_and_leaves_data_untouched():
    x = _data(1_000)
    before = x.copy()
    windows = make_windows(x, W, 10)
    model = ConvAE(F, W)
    hist = train_ae(model, windows, epochs=5, batch_size=32, lr=1e-3,
                    val_windows=windows, device="cpu", verbose=False)
    assert [h["epoch"] for h in hist] == [1, 2, 3, 4, 5]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert "val_loss" in hist[0]
    np.testing.assert_array_equal(x, before)


def test_training_is_reproducible():
    windows = make_windows(_data(400), W, 10)
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        m = ConvAE(F, W)
        runs.append(train_ae(m, windows, epochs=2, batch_size=8, device="cpu",
                             seed=1, verbose=False)[-1]["train_loss"])
    assert runs[0] == pytest.approx(runs[1])


def test_prox_mu_zero_is_plain_training():
    windows = make_windows(_data(400), W, 10)
    out = []
    for mu in (None, 0.0):
        torch.manual_seed(0)
        m = ConvAE(F, W)
        kw = {} if mu is None else {"prox_mu": mu}
        train_ae(m, windows, epochs=2, batch_size=16, device="cpu", seed=1, verbose=False, **kw)
        out.append([p.detach().clone() for p in m.parameters()])
    for a, b in zip(*out):
        assert torch.equal(a, b)


def test_prox_mu_keeps_weights_near_start():
    windows = make_windows(_data(400), W, 10)

    def drift(mu):
        torch.manual_seed(0)
        m = ConvAE(F, W)
        start = [p.detach().clone() for p in m.parameters()]
        hist = train_ae(m, windows, epochs=2, batch_size=16, lr=1e-2, device="cpu", seed=1,
                        verbose=False, prox_mu=mu)
        d = sum(((p.detach() - p0) ** 2).sum().item() for p, p0 in zip(m.parameters(), start))
        return d, hist

    plain, h0 = drift(0.0)
    pulled, h1 = drift(10.0)
    assert pulled < plain
    assert "prox_term" not in h0[-1] and h1[-1]["prox_term"] >= 0


def test_prox_mu_must_be_non_negative():
    with pytest.raises(ValueError):
        train_ae(ConvAE(F, W), make_windows(_data(200), W, 10), epochs=1, device="cpu",
                 verbose=False, prox_mu=-1.0)


def test_stage_conv_ae_shares_everything_but_the_sensor_layers():
    from src.models import StageConvAE, get_parameters, local_keys, shared_keys

    small, big = StageConvAE(5, W), StageConvAE(14, W)
    assert local_keys(small) == ["encoder.0.weight", "encoder.0.bias",
                                 "decoder.4.weight", "decoder.4.bias"]
    assert ([a.shape for a in get_parameters(small, shared_keys(small))]
            == [a.shape for a in get_parameters(big, shared_keys(big))])


def test_prox_term_leaves_local_layers_free():
    from src.models import StageConvAE, local_keys

    windows = make_windows(_data(400)[:, :9], W, 10)

    def moved(mu):
        torch.manual_seed(0)
        m = StageConvAE(9, W)
        start = {k: v.clone() for k, v in m.state_dict().items()}
        train_ae(m, windows, epochs=2, batch_size=16, lr=1e-2, device="cpu", seed=1,
                 verbose=False, prox_mu=mu)
        lk = set(local_keys(m))
        d = {"local": 0.0, "shared": 0.0}
        for k, v in m.state_dict().items():
            d["local" if k in lk else "shared"] += ((v - start[k]) ** 2).sum().item()
        return d

    free, pulled = moved(0.0), moved(100.0)
    assert pulled["shared"] < 0.5 * free["shared"]
    assert pulled["local"] > 0.5 * free["local"]
