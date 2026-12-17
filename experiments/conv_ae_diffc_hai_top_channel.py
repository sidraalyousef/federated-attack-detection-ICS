"""Post-hoc diagnostic: which channels set the psb alarm threshold on HAI?

NOT part of the frozen HAI test, and not a result. It reads HAI's *normal* data only
(no test rows, no labels). On each client's validation slice it rebuilds the psb score
(error / own past 24 h median / own bar, largest over channels) and the 99th-percentile
threshold exactly as ``stream_scores`` does, and counts which channel gives the score in
the seconds above the threshold (the highest 1%).

The weights of the 17 Dec runs are not in git, so models are retrained here with the frozen
recipe. The thresholds of those runs are in the registry: compare them with ``factor``.

    # central: one model on all recordings; pers3: FedAvg 20x1 + SWA, then 3 epochs per client
    python -m experiments.conv_ae_diffc_hai_top_channel --models central pers3 --seeds 0
    # with the original weights instead of retraining (one model, same for every client):
    python -m experiments.conv_ae_diffc_hai_top_channel --weights <run>/central_swa.pt --seeds 0

Input is ``data/processed/hai_scaled.npz`` (``python -m src.data_loaders.hai``). Channels
constant in train are dropped here too, so an older 68-channel cache also works.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loaders.channel_profile import diff_rule_channels, frame
from src.data_loaders.differences import LAG
from src.data_loaders.hai import add_differences_hai, make_segment_windows, segment_bounds
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import DAY_S, fit_sensor_bars, max_ratio, per_sensor_ratios, rolling_median, top_channel
from src.eval.metrics import threshold_from_normal
from src.models import ConvAE, get_parameters, sensor_errors, set_parameters, train_ae
from src.models.online import BAR_STRENGTH

OUT = Path("experiments/conv_ae_diffc_hai_top_channel")


def load_normal(npz) -> tuple[dict, list[dict]]:
    """Train and val (no test data) with D1 difference channels, and the 4 clients."""
    z = np.load(npz)
    feats = [str(f) for f in z["features"]]
    tr, va = z["train"], z["val"]
    keep = [i for i in range(len(feats)) if tr[:, i].min() != tr[:, i].max()]
    d = {"features": [feats[i] for i in keep], "train": tr[:, keep], "val": va[:, keep],
         "train_segments": z["train_segments"], "val_segments": z["val_segments"]}
    d["attack"], d["attack_segments"] = d["val"][:20], d["val_segments"][:20]  # unused filler
    d = add_differences_hai(d, LAG, only=diff_rule_channels(frame(d, "train"), "D1"))
    tb, vb = segment_bounds(d["train_segments"]), segment_bounds(d["val_segments"])
    clients = [{"name": f"H{k + 1}", "train": d["train"][a:b], "val": d["val"][s:e]}
               for k, ((a, b), (s, e)) in enumerate(zip(tb, vb))]
    return d, clients


def new_model(d, seed):
    torch.manual_seed(seed)
    return ConvAE(n_features=d["train"].shape[1], window=WINDOW)


def train_central(d, seed) -> dict:
    m = new_model(d, seed)
    train_ae(m, make_segment_windows(d["train"], d["train_segments"], WINDOW, TRAIN_STRIDE),
             epochs=20, weight_avg="swa", seed=seed, device="cpu")
    return m.state_dict()


def train_fedavg(d, clients, seed, rounds=20) -> ConvAE:
    """In-process FedAvg + server SWA, as ``conv_ae_diffc_fedavg.train_federated``."""
    m = new_model(d, seed)
    g, swa = get_parameters(m), []
    ws = [make_windows(c["train"], WINDOW, TRAIN_STRIDE) for c in clients]
    share = np.array([len(w) for w in ws]) / sum(len(w) for w in ws)
    for r in range(1, rounds + 1):
        res = []
        for w in ws:
            set_parameters(m, g)
            train_ae(m, w, epochs=1, seed=seed * 10000 + r, device="cpu", verbose=False)
            res.append(get_parameters(m))
        g = [sum(s * p for s, p in zip(share, ps)).astype(np.float32) for ps in zip(*res)]
        print(f"  fedavg round {r}/{rounds}", flush=True)
        if r > rounds // 2:
            swa.append([p.astype(np.float64) for p in g])
    set_parameters(m, [np.mean(ps, axis=0).astype(np.float32) for ps in zip(*swa)])
    return m


def personalize(state, d, client, seed, epochs=3) -> dict:
    m = new_model(d, seed)
    m.load_state_dict(state)
    train_ae(m, make_windows(client["train"], WINDOW, TRAIN_STRIDE), epochs=epochs,
             seed=seed * 10000, device="cpu", verbose=False)
    return m.state_dict()




def diagnose(state, d, client) -> tuple[float, pd.DataFrame, dict]:
    """Threshold and per-channel table on one client's validation slice."""
    m = new_model(d, 0)
    m.load_state_dict(state)
    err = np.asarray(sensor_errors(m, make_windows(client["val"], WINDOW, EVAL_STRIDE),
                                   device="cpu"), dtype=float)
    bars = fit_sensor_bars(err, DAY_S, 99.0, strength=BAR_STRENGTH)
    r = per_sensor_ratios(err, None, DAY_S, bars=bars)
    s = max_ratio(r)
    factor = threshold_from_normal(s, q=99.0)
    hot = np.nan_to_num(s, nan=-np.inf) > factor
    top = top_channel(r)[hot]
    ok = ~np.isnan(r).all(axis=1)
    t = pd.DataFrame({
        "channel": d["features"],
        "kind": ["difference" if f.startswith(f"d{LAG}_") else "raw" for f in d["features"]],
        "top_count": np.bincount(top, minlength=r.shape[1]),
        "median_error": np.median(err, axis=0),
        "p99_error": np.percentile(err, 99, axis=0),
        "bar": bars,
        # how many times its usual error a channel needs before it can raise an alarm
        "times_median_to_alarm": factor * bars,
        "p99_score": np.nanpercentile(r[ok], 99, axis=0)})
    t["top_share"] = t["top_count"] / max(hot.sum(), 1)
    t = t.sort_values("top_count", ascending=False)
    # separate spikes: runs of hot seconds at least 60 s apart
    idx = np.flatnonzero(hot)
    events = int(1 + (np.diff(idx) > 60).sum()) if len(idx) else 0
    return float(factor), t, {"seconds_scored": int(ok.sum()), "hot_seconds": int(hot.sum()),
                              "hot_events": events}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--npz", default="data/processed/hai_scaled.npz")
    p.add_argument("--models", nargs="+", default=["central"], choices=["central", "pers3"])
    p.add_argument("--weights", type=Path, default=None, help="use this state dict, no training")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    (a.out / "outputs").mkdir(parents=True, exist_ok=True)
    d, clients = load_normal(a.npz)
    print(f"{len(d['features'])} channels, clients "
          f"{[(c['name'], len(c['train']), len(c['val'])) for c in clients]}", flush=True)
    rows, summ = [], []
    for seed in a.seeds:
        for name in (["weights"] if a.weights else a.models):
            if a.weights:
                st = torch.load(a.weights, map_location="cpu")
                states = [st] * len(clients)
            elif name == "central":
                st = train_central(d, seed)
                torch.save(st, a.out / "outputs" / f"central_seed{seed}.pt")
                states = [st] * len(clients)
            else:
                g = train_fedavg(d, clients, seed).state_dict()
                torch.save(g, a.out / "outputs" / f"fedavg_seed{seed}.pt")
                states = [personalize(g, d, c, seed) for c in clients]
            for c, st in zip(clients, states):
                f, t, info = diagnose(st, d, c)
                rows.append(t.assign(model=name, seed=seed, client=c["name"]))
                summ.append({"model": name, "seed": seed, "client": c["name"], "factor": f, **info,
                             "diff_share": t.loc[t.kind == "difference", "top_share"].sum(),
                             "top3_share": t["top_share"].head(3).sum(),
                             "channels_ever_top": int((t.top_count > 0).sum())})
                print(summ[-1], "\n", t.head(6).to_string(index=False), flush=True)
            pd.concat(rows).to_csv(a.out / "channels.csv", index=False)
            pd.DataFrame(summ).to_csv(a.out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
