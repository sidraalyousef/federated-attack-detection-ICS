"""Version 2 of the CENTRALIZED detector, tuned on SWaT C1 + HAI test1 (17 Dec 2026).

Development only. HAI test2 and SWaT C2-C5 are never scored here: they are kept for one final
run of the chosen setup. (Both were looked at in earlier work, so that final run is not clean.)

Selection rule, FIXED BEFORE ANY RESULT, mean over seeds 0-2 on each dev set:
* eligible: FPR <= 3% on both, and F1 no more than 0.02 below the baseline on either;
* pick the eligible option with the highest average of the two F1 scores.
Baseline: diffc D1 + SWA with the median floor c = 0.3.

Step 1, which channels get a lag-10 difference channel:
* D1   every continuous channel (baseline);
* none no difference channels;
* D1m  D1, only for channels that move (change over 10 s) in at least 1% of normal training
       seconds. On HAI it drops 10 of 60, all setpoint-like; on SWaT it drops none (= D1).
       No labels or tag names. The 1% was set from how often channels move in normal data.

Step 2, how channel ratios become one score (fixed before any step 2 result). Run for D1m and
none, same rule and same baseline as step 1:
* 2a: mean of the top k channels, k in {1 (= max, current), 3, 5}, no smoothing. Per channel
  option, keep the k with the highest average F1 among those with FPR <= 3% on both dev sets;
* 2b: at that k, a trailing mean of the score over 1 (none), 10 or 30 s (past seconds only).
The same scoring is used on validation (threshold) and test. Then the rule picks over everything.

Step 3, window length (fixed before any step 3 result): D1m, max scoring, window 32 s instead
of 60 (30 is not possible: ConvAE needs a multiple of 4). Same rule, same baseline.

    python -m experiments.conv_ae_central_dev --data hai --channels D1m --window 32 --tag _w32
    python -m experiments.conv_ae_central_dev --data hai --channels D1m --seeds 0 1 2
    python -m experiments.conv_ae_central_dev --data hai --channels D1m --topk 1 3 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_winners import metrics
from src.data_loaders.clients import points_from_clients
from src.data_loaders.differences import LAG
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
import src.models.online as online
from src.eval import adaptive
from src.eval.adaptive import ratio_to_threshold
from src.models import ConvAE, sensor_errors, train_ae
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_central_dev")
FLOOR_C = 0.3
MIN_MOVE = 0.01


def pick_channels(d: dict, option: str) -> np.ndarray:
    """Columns of a D1 dict (raw + all differences) to keep for ``option``."""
    diff = np.array([f.startswith(f"d{LAG}_") for f in d["features"]])
    if option == "D1":
        return np.arange(len(diff))
    if option == "none":
        return np.flatnonzero(~diff)
    moves = (np.abs(d["train"]) > 1e-9).mean(axis=0)
    return np.flatnonzero(~diff | (moves >= MIN_MOVE))


def dev_data(data: str, path) -> tuple[dict, dict, object]:
    """``(D1 dict, dev client, training windows maker)``. Only the dev test piece is returned."""
    if data == "swat":
        from experiments.conv_ae_winners import data_for
        from src.data_loaders.clients import split_clients
        from src.data_loaders.preprocessing import prepare_swat
        d = data_for("diffc", prepare_swat(path), rule="D1")
        c = dict(split_clients(d, n_clients=5)[0])
        c["train"], c["val"] = d["train"], d["val"]      # as in conv_ae_winners
        return d, c, lambda x: make_windows(x, WINDOW, TRAIN_STRIDE)
    from experiments.conv_ae_diffc_hai_floor import load
    from src.data_loaders.hai import make_segment_windows
    from src.data_loaders.hai_clients import split_hai_clients
    d = load(path)
    c = split_hai_clients(d)[0]                          # H1: test1 only
    return d, c, lambda x: make_segment_windows(x, d["train_segments"], WINDOW, TRAIN_STRIDE)


class scoring:
    """Within the block, a second's score is the mean of its ``k`` largest channel ratios,
    then a trailing mean over ``smooth`` seconds. ``stream_scores`` scores the stream in
    blocks, so the last ``smooth - 1`` values are carried from block to block."""

    def __init__(self, k: int = 1, smooth: int = 1):
        self.k, self.smooth, self.tail = k, smooth, np.empty(0)

    def _topk(self, ratios):
        x = np.asarray(ratios, dtype=float)
        bad = np.isnan(x).all(axis=1)
        x = np.where(np.isnan(x), -np.inf, x)
        s = x.max(axis=1) if self.k == 1 else np.partition(x, -self.k, axis=1)[:, -self.k:].mean(axis=1)
        s[bad] = np.nan
        return s

    def _smooth(self, s):
        return s if self.smooth == 1 else \
            pd.Series(s).rolling(self.smooth, min_periods=1).mean().to_numpy()

    def _whole(self, ratios):                       # validation: one call
        return self._smooth(self._topk(ratios))

    def _block(self, ratios):                       # stream: one call per block
        s = np.concatenate([self.tail, self._topk(ratios)])
        out = self._smooth(s)[len(self.tail):]
        self.tail = s[len(s) - (self.smooth - 1):] if self.smooth > 1 else self.tail
        return out

    def __enter__(self):
        self.old = adaptive.max_ratio, online.max_ratio
        adaptive.max_ratio, online.max_ratio = self._whole, self._block

    def __exit__(self, *exc):
        adaptive.max_ratio, online.max_ratio = self.old


def get_weights(cache: Path, x_train, windows, seed: int) -> dict:
    if cache.exists():
        return torch.load(cache, map_location="cpu")
    torch.manual_seed(seed)
    net = ConvAE(n_features=x_train.shape[1], window=WINDOW)
    train_ae(net, windows(x_train), epochs=20, weight_avg="swa", seed=seed, device="cpu", verbose=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), cache)
    return net.state_dict()


def main():
    global WINDOW
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=["swat", "hai"], required=True)
    p.add_argument("--path", default=None, help="SWaT raw folder / hai_scaled.npz")
    p.add_argument("--channels", choices=["D1", "none", "D1m"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--topk", type=int, nargs="+", default=[1])
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--smooth", type=int, nargs="+", default=[1])
    p.add_argument("--tag", default="", help="suffix of the runs file")
    p.add_argument("--weights", default=None, help="existing weights, with {seed} in the path")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    WINDOW = a.window
    torch.set_num_threads(a.threads)
    path = a.path or ("data/raw/swat" if a.data == "swat" else "data/processed/hai_scaled.npz")
    d, c, windows = dev_data(a.data, path)
    cols = pick_channels(d, a.channels)
    c = {**c, **{k: c[k][:, cols] for k in ("train", "val", "attack")}}
    x_train = d["train"][:, cols]
    feats = np.array(d["features"])[cols]
    print(f"{a.data} {a.channels}: {len(cols)} channels", flush=True)
    rows = []
    for seed in a.seeds:
        w = Path(a.weights.format(seed=seed)) if a.weights else \
            a.out / "outputs" / f"{a.data}_{a.channels}{f'_w{WINDOW}' if WINDOW != 60 else ''}_seed{seed}.pt"
        net = ConvAE(n_features=len(cols), window=WINDOW)
        net.load_state_dict(get_weights(w, x_train, windows, seed))
        val_err = np.full((len(c["val"]), len(cols)), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(net, make_windows(c["val"], WINDOW, EVAL_STRIDE), device="cpu")
        state = {k: v.clone() for k, v in net.state_dict().items()}
        for k, sm in [(k, sm) for k in a.topk for sm in a.smooth]:
            net.load_state_dict(state)
            with median_floor(plant_floor(val_err, FLOOR_C)), scoring(k, sm):
                o = stream_scores(net, [c["attack"]], val_err, seed=seed, device="cpu", verbose=False,
                                  train_windows=make_windows(c["train"], WINDOW, TRAIN_STRIDE), return_top=True, window=WINDOW)
            s, y, g = points_from_clients([ratio_to_threshold(o["scores"][0], o["thresholds"][0])], [c], window=WINDOW)
            top = pd.Series(feats[o["top"][0][o["scores"][0] > o["factor"]]]).value_counts().head(4)
            rows.append({"data": a.data, "channels": a.channels, "topk": k, "smooth": sm, "window": WINDOW, "seed": seed,
                         "factor": o["factor"],
                         "top_alarm_channels": " ".join(f"{n}:{v}" for n, v in top.items()),
                         **metrics(s, y, g, [c["name"]])})
            r = rows[-1]
            print(f"  seed {seed} top{k} smooth{sm}: thr {r['factor']:.0f} F1 {r['raw_f1']:.3f} FPR {r['fpr']:.2%} "
                  f"AUROC {r['auroc']:.3f} attacks {r['attacks']}/{r['n_attacks']}", flush=True)
            a.out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(a.out / f"runs_{a.data}_{a.channels}{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
