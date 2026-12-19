"""1-D convolutional autoencoder for SWaT windows.

The model reconstructs a window of sensor readings; the anomaly score of a
window is its mean squared reconstruction error.

Shapes
------
Windows from ``make_windows`` are ``(batch, window, sensors)`` = ``(B, 60, 43)``.
``nn.Conv1d`` wants ``(batch, channels, time)``, so ``forward`` permutes to
``(B, 43, 60)`` on the way in and back to ``(B, 60, 43)`` on the way out. The
output therefore has the same shape as the input, and the loss is a plain MSE.

Batches
-------
``make_windows`` returns read-only views that share memory with the 2-D array.
:func:`train_ae` and :func:`score_windows` copy each batch with
``torch.tensor(...)`` (not ``torch.from_numpy``), so only one batch at a time
is materialised and PyTorch never touches the read-only view.

These helpers take any array of windows, so the same code trains the
centralized model, a local-only client model, or one FedAvg round on a client
(the LSTM and linear autoencoders use them too).

    model = ConvAE(n_features=43, window=60)
    history = train_ae(model, make_windows(d["train"]), epochs=20)
    val_scores = score_windows(model, make_windows(d["val"], stride=1))

The two ConvAE models we use (``experiments/CONV_AE.md``):

* **psb_online**: ``ConvAE(43)``, plain training.
* **diffc_psb + SWA**: ``ConvAE(55)`` on the 43 sensors plus 12 difference
  channels, trained with ``train_ae(..., weight_avg="swa")``.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn


class ConvAE(nn.Module):
    """Conv1d encoder (two stride-2 downsamplings) + ConvTranspose1d decoder.

    Time axis: ``window -> window/2 -> window/4 -> window/2 -> window``, so
    ``window`` must be divisible by 4 (60 is). The last layer is linear: scaled
    test values can leave the 0-1 range, and the model should be free to
    reconstruct (or fail to reconstruct) them.
    """

    def __init__(self, n_features: int = 43, window: int = 60,
                 channels: tuple[int, int] = (64, 32), latent: int = 16, kernel: int = 5):
        super().__init__()
        if window % 4:
            raise ValueError(f"window must be divisible by 4, got {window}")
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd so 'same' padding keeps the length")
        c1, c2 = channels
        pad = kernel // 2
        self.n_features = n_features
        self.window = window
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, c1, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel, stride=2, padding=pad), nn.ReLU(),     # W/2
            nn.Conv1d(c2, latent, kernel, stride=2, padding=pad), nn.ReLU(),  # W/4
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, c2, 4, stride=2, padding=1), nn.ReLU(),  # W/2
            nn.ConvTranspose1d(c2, c1, 4, stride=2, padding=1), nn.ReLU(),      # W
            nn.Conv1d(c1, n_features, kernel, padding=pad),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, window, n_features)`` -> reconstruction of the same shape."""
        if x.dim() != 3 or x.shape[1:] != (self.window, self.n_features):
            raise ValueError(
                f"expected (batch, {self.window}, {self.n_features}), got {tuple(x.shape)}"
            )
        z = self.encoder(x.permute(0, 2, 1))   # (B, F, W) for Conv1d
        return self.decoder(z).permute(0, 2, 1)  # back to (B, W, F)


def _device(device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch(windows: np.ndarray, idx, device) -> torch.Tensor:
    # torch.tensor copies: the windows are a read-only view of the 2-D data.
    return torch.tensor(windows[idx], dtype=torch.float32, device=device)


def train_ae(model: nn.Module, train_windows: np.ndarray, epochs: int = 20,
             batch_size: int = 256, lr: float = 1e-3,
             val_windows: np.ndarray | None = None, device=None, seed: int = 0,
             verbose: bool = True, weight_avg: str | None = None,
             swa_start: int | None = None, on_epoch=None,
             prox_mu: float = 0.0, augment=None) -> list[dict]:
    """Train ``model`` to reconstruct ``train_windows`` (normal data only).

    Returns one dict per epoch: ``epoch``, ``train_loss`` and, if
    ``val_windows`` is given, ``val_loss`` (mean window MSE; for monitoring
    only, nothing is selected on it). Shuffling uses ``seed``. Adam, MSE loss.

    ``weight_avg="swa"`` (off by default): stochastic weight averaging. The
    weights saved at the end of each epoch from epoch ``swa_start`` on
    (default: the second half, ``epochs // 2 + 1``) are averaged, with the same
    learning rate, and the model gets the average at the end
    (``torch.optim.swa_utils.AveragedModel``). The optimisation path is exactly
    the default one (same batches, same steps). It makes the result much less
    dependent on the seed (used by diffc_psb). Models with BatchNorm are refused
    (their statistics would need a separate update pass). Per-epoch
    ``val_loss`` is of the running (not averaged) weights.

    ``prox_mu`` (default 0, off): FedProx proximal term (Li et al. 2020). The
    weights the model has when ``train_ae`` is called (in FedProx: the global
    model) are kept, and ``prox_mu / 2 * ||w - w_start||^2`` is added to the
    loss, so local training cannot drift far from them. ``train_loss`` stays
    the plain MSE; the proximal term of the epoch is reported as ``prox_term``.
    With ``prox_mu=0`` training is exactly the default. Layers a model marks as
    local (``local_prefixes``, e.g. ``StageConvAE``'s sensor layers) never go
    to the server, so they are left out of the proximal term.

    ``augment`` (optional, default off): a callable applied to each training batch
    before the forward pass, e.g. ``src.models.augment.WindowAugment``. The model
    reconstructs the augmented batch, so augmented windows count as normal.
    ``train_loss`` is the loss on the augmented batches. With ``augment=None``
    training is exactly the default. Online fine-tuning does not pass it.

    ``on_epoch`` (optional) is called with each epoch's row right after it is
    added to the history, e.g. ``run.epoch_logger()`` from ``src.tracking``.
    It does not change training.
    """
    device = _device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    averaged = None
    if weight_avg is not None:
        from torch.optim.swa_utils import AveragedModel

        if weight_avg != "swa":
            raise ValueError("weight_avg must be None or 'swa'")
        if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
            raise ValueError("weight averaging here does not update BatchNorm statistics")
        swa_start = epochs // 2 + 1 if swa_start is None else int(swa_start)
        if not 1 <= swa_start <= epochs:
            raise ValueError(f"swa_start must be in [1, {epochs}]")
        averaged = AveragedModel(model)
    if prox_mu < 0:
        raise ValueError("prox_mu must be >= 0")
    if prox_mu > 0:
        from .params import _is_local

        prox_params = [p for name, p in model.named_parameters() if not _is_local(model, name)]
        w_start = [p.detach().clone() for p in prox_params]
    else:
        prox_params, w_start = [], None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = len(train_windows)
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = rng.permutation(n)
        total = 0.0
        prox_total = 0.0
        for start in range(0, n, batch_size):
            idx = np.sort(order[start:start + batch_size])  # sorted: faster gather
            x = _batch(train_windows, idx, device)
            if augment is not None:
                x = augment(x)
            opt.zero_grad()
            loss = loss_fn(model(x), x)
            if w_start is not None:
                prox = sum(((p - p0) ** 2).sum() for p, p0 in zip(prox_params, w_start))
                prox_total += prox.item() * len(idx)
                (loss + prox_mu / 2 * prox).backward()
            else:
                loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if averaged is not None and epoch >= swa_start:
            averaged.update_parameters(model)
        row = {"epoch": epoch, "train_loss": total / n}
        if w_start is not None:
            row["prox_term"] = prox_mu / 2 * prox_total / n
        if val_windows is not None:
            row["val_loss"] = float(score_windows(model, val_windows, device=device).mean())
        row["seconds"] = round(time.perf_counter() - t0, 1)
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)
        if verbose:
            val = f"  val {row['val_loss']:.6f}" if "val_loss" in row else ""
            print(f"epoch {epoch:3d}  train {row['train_loss']:.6f}{val}  ({row['seconds']} s)",
                  flush=True)
    if averaged is not None:
        model.load_state_dict(averaged.module.state_dict())
    return history


@torch.no_grad()
def sensor_errors(model: nn.Module, windows: np.ndarray, batch_size: int = 2048,
                  device=None) -> np.ndarray:
    """Squared reconstruction error of each sensor, averaged over the window.

    Shape ``(len(windows), n_features)``. Its mean over sensors equals
    :func:`score_windows`. Used for per-sensor scoring (``src.eval.adaptive``).
    """
    device = _device(device)
    model.to(device).eval()
    out = np.empty((len(windows), windows.shape[2]), dtype=np.float32)
    for start in range(0, len(windows), batch_size):
        sl = slice(start, start + batch_size)
        x = _batch(windows, sl, device)
        out[sl] = ((model(x) - x) ** 2).mean(dim=1).cpu().numpy()
    return out


@torch.no_grad()
def score_windows(model: nn.Module, windows: np.ndarray, batch_size: int = 2048,
                  device=None) -> np.ndarray:
    """Mean squared reconstruction error of each window, shape ``(len(windows),)``.

    Feed the result to ``window_scores_to_points`` (or ``points_from_clients``).
    Score validation and test windows cut with stride 1.
    """
    device = _device(device)
    model.to(device).eval()
    out = np.empty(len(windows), dtype=np.float64)
    for start in range(0, len(windows), batch_size):
        sl = slice(start, start + batch_size)
        x = _batch(windows, sl, device)
        out[sl] = ((model(x) - x) ** 2).mean(dim=(1, 2)).cpu().numpy()
    return out
