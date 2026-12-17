"""Vertical (split) ConvAE: the stages share embeddings instead of weights.

FedAvg on the stage split averages weights, so a stage never learns what the other stages
are doing. Here every stage keeps its own encoder and decoder, and a small server network
combines what they send:

    stage k:  x_k (60 s of its own sensors) -> encoder_k -> embedding z_k    sent to the server
    server:   all z_k -> shared code                                         sent to every stage
    stage k:  shared code -> decoder_k -> reconstruction of x_k

Raw readings, reconstruction errors, scores and thresholds stay on the stage. What crosses
the network per window: ``embed x 15`` numbers up and ``latent x 15`` down, and the matching
gradients in training. Embeddings are not a privacy guarantee: they can leak information
about the readings.

This class holds all parts in one process. Training it with ``train_ae`` gives the same
gradients as running the parts on different machines and passing embeddings and gradients
between them (``tests/test_vertical_ae.py``), so it is a faithful simulation of the training,
without the network.

``exchange=False`` is the control: same parts and number of weights, but the code a stage
gets back is computed from its own embedding only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn


class VerticalConvAE(nn.Module):
    """``groups``: ``{stage: channel indices}``, covering every channel exactly once.

    Input and output are whole-plant windows ``(B, window, channels)``, so ``train_ae`` and
    ``sensor_errors`` work unchanged; inside, encoder k only ever sees the channels of stage
    k. The layers are those of ``ConvAE``, split by stage. Embeddings are linear (no ReLU),
    so a small one cannot go dead in training.
    """

    def __init__(self, groups: Mapping[str, Sequence[int]], window: int = 60, embed: int = 8,
                 latent: int = 16, channels: tuple[int, int] = (64, 32), kernel: int = 5,
                 exchange: bool = True):
        super().__init__()
        idx = [i for g in groups.values() for i in g]
        if sorted(idx) != list(range(len(idx))):
            raise ValueError("groups must cover every channel exactly once")
        if window % 4:
            raise ValueError(f"window must be divisible by 4, got {window}")
        self.groups = {k: list(g) for k, g in groups.items()}
        self.n_features, self.window, self.exchange = len(idx), window, exchange
        self._back = [idx.index(i) for i in range(len(idx))]    # stage order -> plant order
        c1, c2 = channels
        pad = kernel // 2
        self.encoders = nn.ModuleList(nn.Sequential(
            nn.Conv1d(len(g), c1, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel, stride=2, padding=pad), nn.ReLU(),
            nn.Conv1d(c2, embed, kernel, stride=2, padding=pad)) for g in self.groups.values())
        self.server = nn.Sequential(nn.Conv1d(embed * len(self.groups), latent, 1), nn.ReLU())
        self.decoders = nn.ModuleList(nn.Sequential(
            nn.ConvTranspose1d(latent, c2, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(c2, c1, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(c1, len(g), kernel, padding=pad)) for g in self.groups.values())

    def encode(self, k: int, x_k: torch.Tensor) -> torch.Tensor:
        """Stage ``k``: its own window ``(B, window, its channels)`` -> embedding."""
        return self.encoders[k](x_k.permute(0, 2, 1))

    def fuse(self, z: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Server: the stages' embeddings -> the code sent back to each stage."""
        if self.exchange:
            return [self.server(torch.cat(list(z), dim=1))] * len(z)
        return [self.server(torch.cat([v if i == k else torch.zeros_like(v)
                                       for i, v in enumerate(z)], dim=1)) for k in range(len(z))]

    def decode(self, k: int, code: torch.Tensor) -> torch.Tensor:
        """Stage ``k``: the code from the server -> reconstruction of its own window."""
        return self.decoders[k](code).permute(0, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1:] != (self.window, self.n_features):
            raise ValueError(f"expected (batch, {self.window}, {self.n_features}), got {tuple(x.shape)}")
        z = [self.encode(k, x[:, :, g]) for k, g in enumerate(self.groups.values())]
        out = [self.decode(k, c) for k, c in enumerate(self.fuse(z))]
        return torch.cat(out, dim=2)[:, :, self._back]
