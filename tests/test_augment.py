import numpy as np
import torch

from src.models import ConvAE, WindowAugment, train_ae

FEATS = ["LIT101", "FIT101", "P101", "d10_LIT101", "d10_FIT101"]


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.random(n), rng.random(n), rng.integers(0, 2, n),
                         rng.normal(0, 0.1, n), rng.normal(0, 0.1, n)]).astype(np.float32)
    return x


def _windows(x, w=12):
    return np.stack([x[i:i + w] for i in range(0, len(x) - w, 3)])


def test_channel_kinds():
    a = WindowAugment(FEATS, _data())
    assert a.cont.tolist() == [0, 1]
    assert a.disc.tolist() == [2]
    assert a.diff.tolist() == [3, 4]
    assert a.diff_src.tolist() == [0, 1]


def test_zero_strength_is_identity():
    x = torch.tensor(_windows(_data()))
    a = WindowAugment(FEATS, _data(), offset=0, gain=0, noise=0, stretch=0)
    assert torch.equal(a(x), x)


def test_p_zero_is_identity():
    x = torch.tensor(_windows(_data()))
    a = WindowAugment(FEATS, _data(), p=0.0)
    assert torch.allclose(a(x), x)


def test_discrete_stays_discrete_and_shape():
    x = torch.tensor(_windows(_data()))
    y = WindowAugment(FEATS, _data(), p=1.0)(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert set(torch.unique(y[:, :, 2]).tolist()) <= {0.0, 1.0}
    assert not torch.allclose(y[:, :, :2], x[:, :, :2])


def test_gain_scales_difference_channel():
    x = torch.tensor(_windows(_data()))
    a = WindowAugment(FEATS, _data(), offset=0, noise=0, stretch=0, gain=0.05, p=1.0)
    y = a(x)
    g_raw = y[:, :, 0] / x[:, :, 0]
    g_diff = y[:, :, 3] / x[:, :, 3]
    assert torch.allclose(g_raw, g_diff, atol=1e-4)
    assert (g_raw - 1).abs().max() <= 0.05 + 1e-5


def test_offset_leaves_differences():
    x = torch.tensor(_windows(_data()))
    y = WindowAugment(FEATS, _data(), gain=0, noise=0, stretch=0, offset=0.03, p=1.0)(x)
    assert torch.equal(y[:, :, 3:], x[:, :, 3:])
    shift = (y[:, :, 0] - x[:, :, 0])
    assert torch.allclose(shift, shift[:, :1].expand_as(shift), atol=1e-6)
    assert shift.abs().max() <= 0.03 + 1e-6


def test_reproducible():
    x = torch.tensor(_windows(_data()))
    assert torch.equal(WindowAugment(FEATS, _data(), seed=3)(x), WindowAugment(FEATS, _data(), seed=3)(x))


def test_train_ae_with_augment_runs_and_default_unchanged():
    w = _windows(_data(), w=12)
    torch.manual_seed(0)
    m1 = ConvAE(n_features=5, window=12)
    h1 = train_ae(m1, w, epochs=2, seed=0, device="cpu", verbose=False)
    torch.manual_seed(0)
    m2 = ConvAE(n_features=5, window=12)
    h2 = train_ae(m2, w, epochs=2, seed=0, device="cpu", verbose=False, augment=None)
    assert h1[-1]["train_loss"] == h2[-1]["train_loss"]
    torch.manual_seed(0)
    m3 = ConvAE(n_features=5, window=12)
    h3 = train_ae(m3, w, epochs=2, seed=0, device="cpu", verbose=False,
                  augment=WindowAugment(FEATS, _data()))
    assert np.isfinite(h3[-1]["train_loss"]) and h3[-1]["train_loss"] != h1[-1]["train_loss"]
