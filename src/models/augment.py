"""Training-time augmentation of normal windows: small changes that look like normal operating
drift, so the autoencoder learns that "a slightly different level" is still normal.

Applied only while training (``train_ae(..., augment=WindowAugment(...))``). Validation, test
scoring and online fine-tuning never see it. The model reconstructs the augmented window, so the
augmented windows become part of "normal".

Four changes, each applied to a window with probability ``p`` (independently):

* offset   continuous raw channels get a level shift ~ U(-offset, +offset). The raw channels are
           min-max scaled to about [0, 1], so 0.03 = 3% of a channel's training range. One shift
           per channel per window. Difference channels are unchanged (a constant shift does not
           change a difference).
* gain     continuous raw channels are multiplied by g ~ U(1 - gain, 1 + gain), one g per channel
           per window (like a small sensor-calibration change). The difference channel of that
           sensor is multiplied by the same g.
* noise    Gaussian noise with std ``noise`` on continuous raw channels.
* stretch  the whole window is resampled in time around its centre by s ~ U(1 - stretch,
           1 + stretch) (s > 1: the process runs slower). Continuous and difference channels use
           linear interpolation, discrete channels nearest neighbour (so on/off states stay on/off).
           Difference channels are divided by s (a slower process changes less in 10 s).

Discrete raw channels (pumps, valves, setpoints with few values) are only touched by the stretch.
Which channels are continuous is decided without tag names, with the same test as the D1 rule:
more than ``min_distinct`` distinct values in the training data. Difference channels are found
by their ``d<lag>_<sensor>`` name and linked to their sensor.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data_loaders.differences import LAG


class WindowAugment:
    def __init__(self, features, train: np.ndarray, offset: float = 0.03, gain: float = 0.05,
                 noise: float = 0.01, stretch: float = 0.10, p: float = 0.5,
                 min_distinct: int = 5, seed: int = 0):
        feats = [str(f) for f in features]
        prefix = f"d{LAG}_"
        is_diff = np.array([f.startswith(prefix) for f in feats])
        index = {f: i for i, f in enumerate(feats)}
        train = np.asarray(train)
        distinct = np.array([len(np.unique(train[:, i])) for i in range(len(feats))])
        cont = ~is_diff & (distinct > min_distinct)
        self.cont = torch.tensor(np.flatnonzero(cont), dtype=torch.long)
        self.disc = torch.tensor(np.flatnonzero(~is_diff & ~cont), dtype=torch.long)
        self.diff = torch.tensor(np.flatnonzero(is_diff), dtype=torch.long)
        # for each difference channel, the position of its sensor inside self.cont (-1: none)
        cont_pos = {int(c): k for k, c in enumerate(self.cont)}
        self.diff_src = torch.tensor(
            [cont_pos.get(index.get(feats[i][len(prefix):], -1), -1) for i in self.diff.tolist()],
            dtype=torch.long)
        self.offset, self.gain, self.noise, self.stretch, self.p = offset, gain, noise, stretch, p
        self.gen = torch.Generator().manual_seed(seed)
        self.n_features = len(feats)

    def describe(self) -> dict:
        return {"offset": self.offset, "gain": self.gain, "noise": self.noise,
                "stretch": self.stretch, "p": self.p, "continuous": len(self.cont),
                "discrete": len(self.disc), "difference": len(self.diff)}

    def _u(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen)

    def _on(self, b):
        return (torch.rand(b, generator=self.gen) < self.p).float()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, window, features) -> augmented copy, same shape, dtype and device."""
        if x.shape[-1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {x.shape[-1]}")
        dev, dt = x.device, x.dtype
        y = x.detach().cpu().float().clone()
        b, w, _ = y.shape
        nc = len(self.cont)
        has_src = self.diff_src >= 0

        if self.stretch > 0:
            s = 1 + self._on(b) * self._u(b, -self.stretch, self.stretch)        # (B,)
            c = (w - 1) / 2
            pos = (c + (torch.arange(w).float()[None, :] - c) / s[:, None]).clamp(0, w - 1)
            lo = pos.floor().long()
            hi = (lo + 1).clamp(max=w - 1)
            frac = (pos - lo.float())[:, :, None]
            gather = lambda idx: torch.gather(y, 1, idx[:, :, None].expand(-1, -1, y.shape[2]))
            lin = gather(lo) * (1 - frac) + gather(hi) * frac
            near = gather(pos.round().long())
            out = lin.clone()
            out[:, :, self.disc] = near[:, :, self.disc]
            out[:, :, self.diff] = lin[:, :, self.diff] / s[:, None, None]
            y = out

        if nc and self.gain > 0:
            g = 1 + self._on(b)[:, None] * self._u((b, nc), -self.gain, self.gain)   # (B, nc)
            y[:, :, self.cont] *= g[:, None, :]
            if has_src.any():
                d = self.diff[has_src]
                y[:, :, d] *= g[:, self.diff_src[has_src]][:, None, :]

        if nc and self.offset > 0:
            o = self._on(b)[:, None] * self._u((b, nc), -self.offset, self.offset)
            y[:, :, self.cont] += o[:, None, :]

        if nc and self.noise > 0:
            on = self._on(b)[:, None, None]
            y[:, :, self.cont] += on * self.noise * torch.randn((b, w, nc), generator=self.gen)

        return y.to(device=dev, dtype=dt)
