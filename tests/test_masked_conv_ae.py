import numpy as np
import torch

from src.models import sensor_errors, train_ae
from src.models.masked_conv_ae import MaskedConvAE, build_model, channel_groups

FEATS = ["LIT101", "FIT101", "P101", "LIT301", "d10_LIT101", "d10_FIT101"]


def _windows(n=300, w=12, f=len(FEATS), seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, w, f)).astype(np.float32)


def test_difference_shares_group_with_its_sensor():
    g = channel_groups(FEATS, 3)
    assert g[0] == g[4] and g[1] == g[5]
    assert set(g) <= {0, 1, 2}


def test_eval_output_of_a_channel_ignores_its_own_input():
    torch.manual_seed(0)
    m = MaskedConvAE(FEATS, window=12, groups=3).eval()
    x = torch.tensor(_windows(8))
    y1 = m(x)
    for c in range(len(FEATS)):
        same = (m.group == m.group[c]).numpy()
        x2 = x.clone()
        x2[:, :, same] = torch.rand_like(x2[:, :, same])
        assert torch.allclose(m(x2)[:, :, c], y1[:, :, c], atol=1e-5)


def test_train_mode_passes_visible_channels_through():
    torch.manual_seed(0)
    m = MaskedConvAE(FEATS, window=12, groups=3).train()
    x = torch.tensor(_windows(16))
    y = m(x)
    same = (y == x).all(dim=1)                       # (B, F): channel untouched
    for b in range(len(x)):
        hidden = ~same[b]
        assert hidden.any()
        assert len(set(m.group[hidden].tolist())) == 1   # exactly one group hidden


def test_train_ae_swa_sensor_errors_and_reload():
    w = _windows(200)
    torch.manual_seed(0)
    m = MaskedConvAE(FEATS, window=12, groups=3)
    h = train_ae(m, w, epochs=3, seed=0, device="cpu", verbose=False, weight_avg="swa", swa_start=2)
    assert np.isfinite(h[-1]["train_loss"])
    e = sensor_errors(m, w[:20], device="cpu")
    assert e.shape == (20, len(FEATS)) and np.isfinite(e).all()
    m2 = build_model(FEATS, 12, {k: v.clone() for k, v in m.state_dict().items()})
    assert isinstance(m2, MaskedConvAE) and m2.groups == 3
    assert np.allclose(sensor_errors(m2, w[:20], device="cpu"), e)


def test_build_model_plain_conv():
    from src.models import ConvAE
    m = build_model(FEATS, 12)
    assert isinstance(m, ConvAE)
