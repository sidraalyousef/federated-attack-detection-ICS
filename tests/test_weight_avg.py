"""Stochastic weight averaging in ``train_ae`` (``weight_avg="swa"``, used by diffc_psb)."""
import numpy as np
import pytest
import torch
from torch import nn

from src.data_loaders.preprocessing import make_windows
from src.models import ConvAE, score_windows, train_ae

F, W = 5, 12


def _windows(n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    x = 0.5 + 0.3 * np.sin(t / 7 + np.arange(F)) + 0.05 * rng.standard_normal((n, F))
    return make_windows(x.astype(np.float32), W, 2)


def _trained(epochs=4, init_seed=0, **kw):
    torch.manual_seed(init_seed)
    m = ConvAE(n_features=F, window=W, channels=(8, 4), latent=2, kernel=3)
    train_ae(m, _windows(), epochs=epochs, batch_size=32, seed=1, verbose=False, **kw)
    return m


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_swa_equals_mean_of_epoch_snapshots():
    epochs, start = 5, 3
    # the optimisation path is the default one, so the weights at the end of
    # epoch e are those of a default run of e epochs
    snaps = [_state(_trained(epochs=e)) for e in range(start, epochs + 1)]
    swa = _state(_trained(epochs=epochs, weight_avg="swa", swa_start=start))
    for k in swa:
        mean = torch.stack([s[k] for s in snaps]).mean(dim=0)
        torch.testing.assert_close(swa[k], mean, rtol=1e-5, atol=1e-6)


def test_swa_default_start_is_second_half():
    snaps = [_state(_trained(epochs=e)) for e in (3, 4)]    # 4 epochs -> start 3
    swa = _state(_trained(epochs=4, weight_avg="swa"))
    for k in swa:
        torch.testing.assert_close(swa[k], (snaps[0][k] + snaps[1][k]) / 2, rtol=1e-5, atol=1e-6)


def test_averaged_model_same_shapes_and_runs():
    base = _state(_trained())
    m = _trained(weight_avg="swa")
    st = m.state_dict()
    assert st.keys() == base.keys()
    assert all(st[k].shape == base[k].shape for k in base)
    s = score_windows(m, _windows(100, seed=3), device="cpu")
    assert np.isfinite(s).all()


def test_conv_ae_has_no_batchnorm_and_bn_is_refused():
    m = ConvAE(n_features=F, window=W)
    assert not any(isinstance(x, nn.modules.batchnorm._BatchNorm) for x in m.modules())
    bn = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(F * W), nn.Unflatten(1, (W, F)))
    with pytest.raises(ValueError, match="BatchNorm"):
        train_ae(bn, _windows(), epochs=1, weight_avg="swa", verbose=False)


def test_bad_options_raise():
    m = ConvAE(n_features=F, window=W)
    with pytest.raises(ValueError):
        train_ae(m, _windows(), epochs=1, weight_avg="ema", verbose=False)
    with pytest.raises(ValueError):
        train_ae(m, _windows(), epochs=2, weight_avg="swa", swa_start=3, verbose=False)
