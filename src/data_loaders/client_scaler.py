"""Per-client scaling: refit the min-max scaler on each client's own training data.

``prepare_swat`` / ``prepare_hai`` fit one scaler on the pooled training data
(``--scaler global``, the default). With ``--scaler client`` every client uses
only its own training part, for both kinds of scaling:

* raw sensors: min-max on the client's train;
* difference channels: largest absolute change on the client's train.

Validation and attack data never influence the scaler, as before.

    clients = split_clients(d)                         # or by stage, or HAI
    clients = apply_scaler(clients, d, "client")

What to expect:

* **Stage split: no change at all.** Sensors are scaled one by one and a stage
  has its sensors' whole training period, so its own scaler *is* the global one.
* **Time split and HAI: different inputs.** The same scaled value then stands for
  different physical values on different clients, which makes the shared FedAvg /
  FedProx model's job harder. Values outside 0-1 also become more common.
* **A sensor that never moves in a client's train** has no range. It gets range 1
  in the sensor's own unit, the rule of ``fit_minmax``, so nothing is borrowed
  from the other clients.

Still shared by all clients, because the model needs the same channels everywhere:
which sensors are dropped and which ones get a difference channel. Differences are
computed before the split, as with the global scaler.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

SCALERS = ("global", "client")
_PARTS = ("train", "val", "attack")


def add_scaler_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--scaler", choices=SCALERS, default="global",
                   help="global: one scaler fitted on all clients' training data (default); "
                        "client: each client fits its own on its own training data")


def scaler_tag(scaler: str) -> str:
    """Run-name suffix: ``" client-scaler"``; the global scaler keeps the old names."""
    return " client-scaler" if scaler == "client" else ""


def scale_per_client(clients: Sequence[Mapping], d: Mapping) -> list[dict]:
    """Copies of ``clients`` scaled with each client's own training data.

    ``d`` is the dict the clients were split from (it holds the global scaler).
    Adds ``scaler`` = ``(min, range)`` of the client's raw sensors in sensor units.
    """
    if "scaler" not in d:
        raise ValueError("d has no 'scaler': use the output of prepare_swat / prepare_hai")
    g_lo, g_rng = (np.asarray(a, dtype=np.float64) for a in d["scaler"])
    n_raw = len(g_lo)
    features = list(d["features"])
    diff_scale = np.asarray(d.get("diff_scale", ()), dtype=np.float64)
    if len(features) != n_raw + len(diff_scale):
        raise ValueError(f"{len(features)} features, but {n_raw} scaled sensors and "
                         f"{len(diff_scale)} difference channels")
    index = {f: i for i, f in enumerate(features)}
    prefix = f"d{d['diff_lag']}_" if len(diff_scale) else ""

    out = []
    for c in clients:
        cols = np.array([index[f] for f in c.get("features", features)])  # stage: own columns
        if c["train"].shape[1] != len(cols):
            raise ValueError(f"{c['name']}: {c['train'].shape[1]} columns, expected {len(cols)}")
        # Refit on the globally scaled values. Min-max scaling is linear, so this gives
        # the same result as fitting on the raw values, and exactly (0, 1) when the
        # client's range is the global one.
        lo = c["train"].min(axis=0).astype(np.float64)
        rng = c["train"].max(axis=0).astype(np.float64) - lo
        raw = cols < n_raw
        own = {}                                         # sensor -> range, global units
        for j in np.flatnonzero(raw):
            if rng[j] == 0:
                rng[j] = 1.0 / g_rng[cols[j]]            # 1 in the sensor's own unit
            own[cols[j]] = rng[j]
        for j in np.flatnonzero(~raw):
            lo[j] = 0.0                                  # differences keep their zero
            rng[j] = np.abs(c["train"][:, j]).max()
            if rng[j] == 0:                              # no change in train: scale 1
                i = cols[j]
                rng[j] = own[index[features[i][len(prefix):]]] / diff_scale[i - n_raw]
        new = dict(c)
        for k in _PARTS:
            new[k] = ((c[k] - lo) / rng).astype(np.float32)
        s = cols[raw]
        new["scaler"] = (g_lo[s] + lo[raw] * g_rng[s], rng[raw] * g_rng[s])
        out.append(new)
    return out


def apply_scaler(clients: Sequence[Mapping], d: Mapping, scaler: str) -> list[dict]:
    """``"global"``: the clients unchanged. ``"client"``: :func:`scale_per_client`."""
    if scaler not in SCALERS:
        raise ValueError(f"scaler must be one of {SCALERS}, got {scaler!r}")
    return scale_per_client(clients, d) if scaler == "client" else list(clients)


def check_weights_scaler(weights: Path, scaler: str) -> None:
    """Raise if ``weights`` come from a run with the other scaler.

    Reads ``config.json`` next to the file (nothing to check if there is none).
    Runs made before ``--scaler`` existed used the global scaler.
    """
    cfg = Path(weights).parent / "config.json"
    if cfg.is_file():
        old = json.loads(cfg.read_text(encoding="utf-8"))["config"].get("scaler", "global")
        if old != scaler:
            raise ValueError(f"{weights} was trained with --scaler {old}, this run uses {scaler}")
