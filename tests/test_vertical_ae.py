"""Vertical ConvAE (shared embeddings) and its experiment script."""
import json
import sys

import numpy as np
import pytest
import torch

import experiments.conv_ae_vertical as exp
from src.models.vertical_ae import VerticalConvAE

GROUPS = {"S1": [0, 3], "S2": [1, 4, 5], "S3": [2]}
W = 12


def _net(exchange=True):
    torch.manual_seed(0)
    return VerticalConvAE(GROUPS, window=W, embed=3, latent=4, exchange=exchange)


def test_output_keeps_the_channel_order():
    net, x = _net(), torch.rand(2, W, 6)
    out = net(x)
    assert out.shape == x.shape
    z = [net.encode(k, x[:, :, g]) for k, g in enumerate(GROUPS.values())]
    for k, (g, code) in enumerate(zip(GROUPS.values(), net.fuse(z))):
        torch.testing.assert_close(out[:, :, g], net.decode(k, code))


def test_only_exchange_lets_a_stage_see_the_others():
    x = torch.rand(2, W, 6)
    x2 = x.clone()
    x2[:, :, GROUPS["S1"]] += 1.0
    for exchange in (True, False):
        net = _net(exchange)
        same = torch.equal(net(x)[:, :, GROUPS["S2"]], net(x2)[:, :, GROUPS["S2"]])
        assert same is not exchange
    n = [sum(p.numel() for p in _net(e).parameters()) for e in (True, False)]
    assert n[0] == n[1]


@pytest.mark.parametrize("exchange", [True, False])
def test_joint_training_equals_passing_embeddings_and_gradients(exchange):
    """The separate parties, exchanging only z, codes and their gradients, get exactly the
    gradients of the one-process model."""
    x = torch.rand(4, W, 6)
    joint, split = _net(exchange), _net(exchange)
    torch.nn.functional.mse_loss(joint(x), x).backward()

    parts = [x[:, :, g] for g in GROUPS.values()]
    z_local = [split.encode(k, p) for k, p in enumerate(parts)]
    z_sent = [z.detach().requires_grad_() for z in z_local]             # stages -> server
    codes = split.fuse(z_sent)
    codes_sent = [c.detach().requires_grad_() for c in codes]           # server -> stages
    for k, (p, c) in enumerate(zip(parts, codes_sent)):
        (((split.decode(k, c) - p) ** 2).sum() / x.numel()).backward()  # each stage's own loss
    torch.autograd.backward(codes, [c.grad for c in codes_sent])        # code gradients -> server
    for z, s in zip(z_local, z_sent):
        z.backward(s.grad)                                              # embedding gradients -> stages
    for (name, a), b in zip(joint.named_parameters(), split.parameters()):
        torch.testing.assert_close(a.grad, b.grad, msg=lambda m, name=name: f"{name}: {m}")


def test_groups_must_cover_every_channel_once():
    with pytest.raises(ValueError, match="exactly once"):
        VerticalConvAE({"S1": [0, 1], "S2": [1, 2]}, window=W)


def test_burst_rate_counts_normal_seconds_only():
    s, y = np.zeros(3 * 3600), np.zeros(3 * 3600, int)
    s[3600:5400] = 2.0
    y[3600:4500] = 1
    assert exp.burst_rate(s, y, (1, 2)) == pytest.approx(900 / 2700)


def test_script_runs_end_to_end(tmp_path, monkeypatch):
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
    monkeypatch.setattr(exp, "prepare_swat", lambda raw: d)
    monkeypatch.setattr(exp, "data_for", lambda model, d0, rule: d0)
    monkeypatch.setattr(exp, "attack_bounds", lambda ts, k: [(0, 800), (800, 2400), (2400, 2700),
                                                             (2700, 2900), (2900, 4000)])
    monkeypatch.setattr(sys, "argv", ["x", "--epochs", "2", "--no-register", "--out", str(tmp_path)])
    exp.main()
    (run_dir,) = tmp_path.iterdir()
    res = json.loads((run_dir / "results.json").read_text())["results"]
    assert set(res) == {"exchange", "no-exchange"}
    assert {r["rule"] for r in res["exchange"]["runs"]} == {"stage p99", "stage sidak"}
    assert {r["stage"] for r in res["exchange"]["stages"]} == {"S1", "S2", "S3+6", "S4", "S5"}
    assert (run_dir / "scores_exchange.npz").exists() and (run_dir / "no-exchange.pt").exists()
