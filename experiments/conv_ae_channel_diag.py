"""Why do AIT203 drift and FIT503/FIT504 raise alarms? Look inside the psb scoring (diagnostic).

Streams version 2 (``conv_ae_central_final`` setup: D1m channels, median floor c = 0.3, psb
with bar strength 0.25, online fine-tuning every 6 h) through SWaT C1-C5 twice, with the same
weights and seed: clean, and with AIT203 shifted by ``--delta`` from the start of C2 (as in
``conv_ae_drift_test``). For each watched channel it records, per window:

* raw    the channel's (scaled) input value
* error  its reconstruction error (by the model before that block's fine-tuning)
* median its past-24 h rolling median error, with the floor applied (the denominator)
* ratio  error / median / bar, divided by the alarm threshold (> 1 alone would alarm)

and per 6 h block whether fine-tuning ran and on how many windows. Validation (where the bars
and threshold come from) is shown before hour 0.

Outputs in ``--out``: ``diag_seed<N>.png`` (per-minute means, ratio as per-minute max),
``diag_seed<N>_summary.csv`` (per scenario, client and channel) and ``diag_seed<N>_blocks.csv``
(fine-tuning log). A short text summary is printed too.

    python -m experiments.conv_ae_channel_diag --seed 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import src.models.online as online
from experiments.conv_ae_central_dev import FLOOR_C, pick_channels
from experiments.conv_ae_central_final import load
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval import adaptive
from src.eval.adaptive import DAY_S, max_ratio, top_channel
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_channel_diag")
WEIGHTS = "experiments/conv_ae_winners/outputs/final/weights/diffc_D1_seed{seed}.pt"


class spy:
    """Record what ``stream_scores`` computes per block, for the watched channel indices."""

    def __init__(self, idx):
        self.idx, self.blocks, self.bars = list(idx), [], None

    def __enter__(self):
        self.orig = online.per_sensor_ratios

        def wrapped(e, history=None, window=DAY_S, min_periods=600, bars=None):
            r = self.orig(e, history, window, min_periods=min_periods, bars=bars)
            med = adaptive.rolling_median(np.asarray(e, dtype=float), history, window, min_periods)
            self.bars = bars
            self.blocks.append({"error": np.asarray(e)[:, self.idx], "median": med[:, self.idx],
                                "ratio": r[:, self.idx], "score": max_ratio(r), "top": top_channel(r)})
            return r

        online.per_sensor_ratios = wrapped
        return self

    def __exit__(self, *exc):
        online.per_sensor_ratios = self.orig


def stream(state, series, val_err, train_w, seed, idx):
    net = ConvAE(n_features=val_err.shape[1], window=WINDOW)
    net.load_state_dict(state)
    with median_floor(plant_floor(val_err, FLOOR_C)), spy(idx) as sp:
        o = stream_scores(net, series, val_err, seed=seed, device="cpu", verbose=False,
                          train_windows=train_w)
        hist = val_err[~np.isnan(val_err).all(axis=1)]
        vr = adaptive.per_sensor_ratios(hist, None, DAY_S, bars=sp.bars)
        vmed = adaptive.rolling_median(hist, None, DAY_S, 600)
    cat = {k: np.concatenate([b[k] for b in sp.blocks]) for k in sp.blocks[0]}
    val = {"error": hist[:, idx], "median": vmed[:, idx], "ratio": vr[:, idx]}
    return o, cat, val


def per_minute(t, y, how="mean"):
    df = pd.DataFrame(np.c_[t // 60, y])
    g = df.groupby(0)
    out = g.max() if how == "max" else g.mean()
    return out.index.to_numpy() / 60.0, out.to_numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--path", default="data/raw/swat")
    p.add_argument("--drift", default="AIT203", help="sensor that drifts")
    p.add_argument("--delta", type=float, default=0.3, help="offset, scaled units")
    p.add_argument("--watch", nargs="+", default=["AIT203", "FIT503", "FIT504"])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    d, streams = load("swat", a.path)
    cols = pick_channels(d, "D1m")
    clients, train, val = streams[0]
    feats = list(np.array(d["features"])[cols])
    idx = [feats.index(c) for c in a.watch]
    dch = feats.index(a.drift)
    names = [c["name"] for c in clients]
    clean = [c["attack"][:, cols] for c in clients]
    drifted = [x.copy() for x in clean]
    for x, n in zip(drifted, names):
        if n != "C1":
            x[:, dch] += a.delta
    state = torch.load(a.weights.format(seed=a.seed), map_location="cpu")
    net = ConvAE(n_features=len(cols), window=WINDOW)
    net.load_state_dict(state)
    val_err = np.full((len(val), len(cols)), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, make_windows(val[:, cols], WINDOW, EVAL_STRIDE), device="cpu")
    train_w = make_windows(train[:, cols], WINDOW, TRAIN_STRIDE)

    # per-window time (second at the window's end), client name, label, raw value
    t, grp, lab, raw = [], [], [], {}
    off = 0
    for c, x in zip(clients, clean):
        n_w = len(x) - WINDOW + 1
        t.append(off + np.arange(n_w) + WINDOW - 1)
        grp.append(np.full(n_w, c["name"]))
        lab.append(np.asarray(c["attack_labels"])[WINDOW - 1:])
        off += len(x)
    t, grp, lab = np.concatenate(t), np.concatenate(grp), np.concatenate(lab).astype(bool)
    for sc, ser in (("clean", clean), ("drifted", drifted)):
        raw[sc] = np.concatenate([x[WINDOW - 1:, idx] for x in ser])

    runs, rows, blocks = {}, [], []
    for sc, ser in (("clean", clean), ("drifted", drifted)):
        print(f"streaming {sc} ...", flush=True)
        o, cat, vv = stream(state, ser, val_err, train_w, a.seed, idx)
        thr = o["factor"]
        runs[sc] = (o, cat, vv, thr)
        alarm = cat["score"] > thr
        for g in names:
            m = grp == g
            normal = m & ~lab
            for j, ch in enumerate(a.watch):
                rr = cat["ratio"][:, j] / thr
                rows.append({"scenario": sc, "client": g, "channel": ch,
                             "raw_mean": float(np.nanmean(raw[sc][m, j])),
                             "error_median": float(np.nanmedian(cat["error"][m, j])),
                             "rolling_median": float(np.nanmedian(cat["median"][m, j])),
                             "ratio_over_thr_median": float(np.nanmedian(rr[m])),
                             "ratio_over_thr_p99": float(np.nanpercentile(rr[m], 99)),
                             "share_of_false_alarms_set": float(
                                 ((cat["top"] == idx[j]) & alarm & normal).sum()
                                 / max((alarm & normal).sum(), 1)),
                             "fpr_client": float((alarm & normal).sum() / max(normal.sum(), 1))})
        for u in o["updates"]:
            blocks.append({"scenario": sc, "client": names[u["series"]], "start_s": u["start"], "end_s": u["end"],
                           "alarm_rate": u["alarm_rate"], "updated": u.get("updated"),
                           "n_finetune": u.get("n_finetune")})
    summ, blk = pd.DataFrame(rows), pd.DataFrame(blocks)
    summ.to_csv(a.out / f"diag_seed{a.seed}_summary.csv", index=False)
    blk.to_csv(a.out / f"diag_seed{a.seed}_blocks.csv", index=False)

    with pd.option_context("display.width", 160, "display.float_format", "{:.4g}".format):
        print(f"\nthreshold: clean {runs['clean'][3]:.1f}, drifted {runs['drifted'][3]:.1f}")
        print("\nper client and channel (ratio = error / median / bar / threshold):")
        print(summ.to_string(index=False))
        print("\nfine-tuning per client (blocks updated / blocks, mean windows used):")
        print(blk.groupby(["scenario", "client"]).agg(updated=("updated", "sum"), blocks=("updated", "size"),
                                                      n_ft=("n_finetune", "mean"),
                                                      alarm_rate=("alarm_rate", "mean")).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(a.watch)
    fig, ax = plt.subplots(4 * n + 1, 1, figsize=(16, 2.0 * (4 * n + 1)), sharex=True)
    colors = {"clean": "tab:blue", "drifted": "tab:orange"}
    att = per_minute(t, lab.astype(float))
    c2 = t[grp == "C2"][0] / 3600 if (grp == "C2").any() else None
    for sc in ("clean", "drifted"):
        o, cat, vv, thr = runs[sc]
        nv = len(vv["error"])
        for j, ch in enumerate(a.watch):
            series = [("raw", raw[sc][:, j], None, "mean"), ("error", cat["error"][:, j], vv["error"][:, j], "mean"),
                      ("median", cat["median"][:, j], vv["median"][:, j], "mean"),
                      ("ratio / thr", cat["ratio"][:, j] / thr, vv["ratio"][:, j] / thr, "max")]
            for k, (lbl, ys, yv, how) in enumerate(series):
                axk = ax[4 * j + k]
                x, y = per_minute(t, ys, how)
                axk.plot(x, y, lw=0.6, color=colors[sc], label=sc)
                if yv is not None:
                    xv, yvm = per_minute(np.arange(nv), yv, how)
                    axk.plot(xv - nv / 3600, yvm, lw=0.6, color=colors[sc], alpha=0.6)
                if lbl != "raw":
                    axk.set_yscale("log")
                if lbl == "ratio / thr":
                    axk.axhline(1, color="k", lw=0.6, ls="--")
                axk.set_ylabel(f"{ch}\n{lbl}", fontsize=8)
        x, y = per_minute(t, cat["score"] / thr, "max")
        ax[-1].plot(x, y, lw=0.6, color=colors[sc], label=sc)
        for _, u in blk[(blk.scenario == sc) & (blk.updated == False)].iterrows():  # noqa: E712
            s0 = t[grp == u.client][0] - (WINDOW - 1) + u.start_s
            ax[-1].axvspan(s0 / 3600, (s0 + u.end_s - u.start_s) / 3600, color=colors[sc], alpha=0.12)
    ax[-1].axhline(1, color="k", lw=0.6, ls="--")
    ax[-1].set_yscale("log")
    ax[-1].set_ylabel("plant score / thr\n(shade: no fine-tune)", fontsize=8)
    ax[-1].set_xlabel("hours (validation < 0, attack file from 0)")
    for axk in ax:
        top = axk.get_ylim()[1]
        axk.fill_between(att[0], 0, np.where(att[1][:, 0] > 0, top, 0), color="red", alpha=0.08, step="mid")
        if c2 is not None:
            axk.axvline(c2, color="grey", lw=0.8)
        axk.axvline(0, color="grey", lw=0.8, ls=":")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title(f"Version 2, seed {a.seed}: {a.drift} +{a.delta} from C2 (grey line). Red: attacks.")
    fig.tight_layout()
    png = a.out / f"diag_seed{a.seed}.png"
    fig.savefig(png, dpi=110)
    print(f"\nsaved {png}")


if __name__ == "__main__":
    main()
