"""Masked-channel ConvAE: predict each sensor from the OTHER sensors (relationship model).

Same layers as ``ConvAE``, but the model never sees the channels it is asked to rebuild:

* Channels are split into ``groups`` fixed groups (random, seeded). A raw sensor and its
  difference channel (``d<lag>_<sensor>``) are always in the same group, so the difference
  cannot leak the hidden value.
* Training (``model.train()``): in every window one random group is hidden (set to 0, plus a
  0/1 "hidden" flag channel per input channel). The output for visible channels is the input
  itself, so ``train_ae``'s plain MSE only gets gradient from the hidden channels: the model
  learns to predict sensors from the rest of the plant.
* Scoring (``model.eval()``, as in ``sensor_errors``): every window is run ``groups`` times,
  hiding one group each time; each channel's output comes from the pass where it was hidden.
  A sensor whose values look normal on their own but no longer fit the other sensors (replay,
  freeze, small in-range bias) gets a large error.

Works unchanged with ``train_ae`` (incl. SWA), ``sensor_errors``, ``stream_scores`` and FedAvg.
Scoring costs ``groups`` forward passes per window.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.data_loaders.differences import LAG


def channel_groups(features, groups: int, seed: int = 0) -> np.ndarray:
    feats = [str(f) for f in features]
    prefix = f"d{LAG}_"
    unit = [f[len(prefix):] if f.startswith(prefix) and f[len(prefix):] in feats else f for f in feats]
    names = sorted(set(unit))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    gid = {names[i]: r % groups for r, i in enumerate(order)}
    return np.array([gid[u] for u in unit], dtype=np.int64)


class MaskedConvAE(nn.Module):
    def __init__(self, features, window: int = 60, groups: int = 8, channels=(64, 32),
                 latent: int = 16, kernel: int = 5, seed: int = 0):
        super().__init__()
        if window % 4:
            raise ValueError(f"window must be divisible by 4, got {window}")
        n = len(features)
        self.n_features, self.window, self.groups = n, window, groups
        self.register_buffer("group", torch.tensor(channel_groups(features, groups, seed)))
        c1, c2 = channels
        pad = kernel // 2
        self.encoder = nn.Sequential(
            nn.Conv1d(2 * n, c1, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel, stride=2, padding=pad), nn.ReLU(),
            nn.Conv1d(c2, latent, kernel, stride=2, padding=pad), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, c2, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(c2, c1, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(c1, n, kernel, padding=pad),
        )

    def _predict(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden``: (B, F) bool. Returns the full prediction (B, W, F)."""
        m = hidden[:, None, :].to(x.dtype).expand_as(x)
        z = self.encoder(torch.cat([x * (1 - m), m], dim=2).permute(0, 2, 1))
        return self.decoder(z).permute(0, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1:] != (self.window, self.n_features):
            raise ValueError(f"expected (batch, {self.window}, {self.n_features}), got {tuple(x.shape)}")
        if self.training:
            g = torch.randint(self.groups, (x.shape[0],), device=x.device)
            hidden = self.group[None, :] == g[:, None]
            return torch.where(hidden[:, None, :], self._predict(x, hidden), x)
        out = torch.empty_like(x)
        for g in range(self.groups):
            sel = self.group == g
            if not sel.any():
                continue
            pred = self._predict(x, sel[None, :].expand(x.shape[0], -1))
            out[:, :, sel] = pred[:, :, sel]
        return out


def build_model(features, window: int, state: dict | None = None, kind: str = "conv", groups: int = 8):
    """A ConvAE or MaskedConvAE; with ``state``, the kind and groups are read from it."""
    from .conv_ae import ConvAE
    if state is not None and "group" in state:
        kind, groups = "masked", int(state["group"].max()) + 1
    net = MaskedConvAE(features, window, groups) if kind == "masked" else ConvAE(len(features), window)
    if state is not None:
        net.load_state_dict(state)
    return net
