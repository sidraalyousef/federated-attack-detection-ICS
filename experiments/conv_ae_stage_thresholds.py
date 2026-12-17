"""Why does the stage split raise false alarms: the alarm rule, or the separate models?

The stage split changes several things at once: every stage gets its own model (it no
longer sees the other stages' sensors), its own alarm threshold, and its own online
fine-tuning. Here the model stays the saved **centralized** diffc_psb + SWA model, and the
stage-split alarm rule is put on top of it. Nothing is trained from scratch.

One stream over the whole attack file, like the stage runs. Three alarm rules:

* ``plant``:        one threshold on the largest ratio over all channels (centralized rule);
* ``stage p99``:    each stage has its own 99th-percentile threshold on its own channels,
                    and the plant alarms when any stage does (the stage-split rule);
* ``stage sidak``:  the same at percentile ``100 * 0.99 ** (1 / n_stages)``.

and two ways to choose the windows for online fine-tuning (``--gates``):

* ``plant``: windows below the plant threshold (as the centralized model). All three rules
  are read from this one stream, so they differ in the thresholds only.
* ``stage``: windows where *every* stage is below its own p99 threshold, so the stage
  alarms also hold back the adaptation. Stricter than the real stage split, where a stage
  is only held back by its own alarms.

How to read it (C2-C5 false alarms; separate stage models, local-only seed 0: 24.8%):

* ``stage p99`` jumps towards 25% with gate ``plant``   -> the thresholds are the cause;
* low with gate ``plant`` but high with gate ``stage``  -> alarms blocking the adaptation;
* low with both                                         -> the separate models are the
  cause: a stage needs information from the others.

``alarm_channels.csv`` lists which sensor sets off each stage's false alarms.
This is a diagnostic on SWaT, the development set: it picks no setting.

    python -m experiments.conv_ae_stage_thresholds --seeds 0        # a few minutes
    python -m experiments.conv_ae_stage_thresholds --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_winners import SPLITS, data_for, metrics
from src.data_loaders.clients import attack_bounds, split_clients_by_stage
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    TRAIN_STRIDE,
    WINDOW,
    make_windows,
    prepare_swat,
)
from src.eval.adaptive import (
    DAY_S,
    fit_sensor_bars,
    max_ratio,
    per_sensor_ratios,
    top_channel,
)
from src.eval.metrics import (
    get_segments,
    threshold_from_normal,
    window_scores_to_points,
)
from src.models import ConvAE, sensor_errors, train_ae
from src.models.online import BAR_STRENGTH

OUT = Path("experiments/conv_ae_stage_thresholds/outputs")
WEIGHTS = Path("experiments/conv_ae_winners/outputs/final/weights")


def stream_by_stage(model, x, val_err, train_windows, groups: dict, gate: str = "plant", *,
                    window: int = WINDOW, threshold_window: int = DAY_S, q: float = 99.0,
                    update_every: int = 6 * 3_600, finetune_epochs: int = 3,
                    finetune_lr: float = 1e-4, finetune_stride: int = TRAIN_STRIDE,
                    min_update: int = 200, batch_size: int = 256, seed: int = 0,
                    device=None, verbose: bool = False) -> dict:
    """``stream_scores`` (plain psb, one series) that also keeps the score of each stage.

    ``groups``: ``{stage: channel indices}``. With ``gate="plant"`` the plant scores, the
    threshold and the fine-tuned weights are exactly those of ``stream_scores`` (tested).
    Returns ``scores`` and ``val_scores`` (``{"plant" or stage: one score per window}``),
    ``top`` (``{stage: channel index with the largest ratio}``) and the log ``updates``.
    """
    if gate not in ("plant", "stage"):
        raise ValueError("gate must be 'plant' or 'stage'")
    rng = np.random.default_rng(seed)
    history = np.asarray(val_err, dtype=float)
    history = history[~np.isnan(history).all(axis=1)]
    bars = fit_sensor_bars(history, threshold_window, q, strength=BAR_STRENGTH)

    def by_stage(r):
        return {"plant": max_ratio(r), **{k: max_ratio(r[:, c]) for k, c in groups.items()}}

    val_scores = by_stage(per_sensor_ratios(history, None, threshold_window, bars=bars))
    p99 = {k: threshold_from_normal(v, q=q) for k, v in val_scores.items()}
    w = make_windows(x, window, 1)
    scores = {k: np.empty(len(w)) for k in val_scores}
    top = {k: np.full(len(w), -1, dtype=np.int64) for k in groups}
    updates = []
    for a in range(0, len(w), update_every):
        b = min(a + update_every, len(w))
        e = sensor_errors(model, w[a:b], device=device)        # model before this block's update
        r = per_sensor_ratios(e, history, threshold_window, bars=bars)
        history = np.vstack([history, e])[-threshold_window:]
        s = by_stage(r)
        for k, v in s.items():
            scores[k][a:b] = v
        for k, c in groups.items():
            t = top_channel(r[:, c])
            top[k][a:b] = np.where(t >= 0, np.asarray(c)[t], -1)
        below = (s["plant"] < p99["plant"] if gate == "plant"
                 else np.all([s[k] < p99[k] for k in groups], axis=0))
        calm = (a + np.flatnonzero(below))[::finetune_stride]
        updated = len(calm) >= min_update
        if updated:
            n_replay = min(len(calm), len(train_windows))
            replay = np.sort(rng.choice(len(train_windows), size=n_replay, replace=False))
            train_ae(model, np.concatenate([w[calm], train_windows[replay]]),
                     epochs=finetune_epochs, batch_size=batch_size, lr=finetune_lr,
                     device=device, seed=int(rng.integers(1 << 31)), verbose=False)
        updates.append({"start": a, "end": b, "n_finetune": len(calm), "updated": updated,
                        **{f"alarm_{k}": float(np.nanmean(s[k] > p99[k])) for k in s}})
        if verbose:
            print(f"    hours {a / 3600:5.0f}-{b / 3600:<4.0f} alarms " + "  ".join(
                f"{k} {updates[-1][f'alarm_{k}']:.0%}" for k in s)
                  + ("" if updated else "   (no fine-tuning)"), flush=True)
    return {"scores": scores, "val_scores": val_scores, "top": top, "updates": updates}


def stage_ratios(out: dict, q: float) -> tuple[dict, dict]:
    """Each stage's score / its own threshold at percentile ``q``, and the thresholds."""
    thr = {k: threshold_from_normal(v, q=q) for k, v in out["val_scores"].items()}
    return {k: s / thr[k] for k, s in out["scores"].items()}, thr


def without_longest(scores, labels) -> np.ndarray:
    """``scores`` with the longest attack left out (NaN)."""
    a, b = max(get_segments(labels), key=lambda t: t[1] - t[0])
    s = scores.copy()
    s[a:b] = np.nan
    return s


def basic(s, y) -> dict:
    """F1, recall and false-alarm rate at threshold 1 (NaN seconds left out)."""
    ok = ~np.isnan(s)
    al, y = s[ok] > 1, np.asarray(y)[ok] == 1
    tp = int((al & y).sum())
    return {"raw_f1": 2 * tp / max(al.sum() + y.sum(), 1), "recall": tp / max(y.sum(), 1),
            "fpr": float((al & ~y).sum() / max((~y).sum(), 1))}


def evaluate_stream(out: dict, d: dict, periods, gate: str, seed: int):
    """Rows for ``runs.csv``, ``stages.csv`` and ``alarm_channels.csv``, and the points."""
    y, n = np.asarray(d["attack_labels"]).astype(int), len(d["attack"])
    stages = list(out["top"])
    test = np.isin(periods, SPLITS["C2-C5 (test)"])
    base = {"seed": seed, "gate": gate}
    r99, t99 = stage_ratios(out, 99.0)
    rsd, _ = stage_ratios(out, 100 * 0.99 ** (1 / len(stages)))
    points = {"plant": r99["plant"],
              "stage p99": np.max([r99[k] for k in stages], axis=0),
              "stage sidak": np.max([rsd[k] for k in stages], axis=0)}
    if gate == "stage":
        points = {"stage p99": points["stage p99"]}
    points = {k: window_scores_to_points(v, n, WINDOW, EVAL_STRIDE) for k, v in points.items()}
    runs = []
    for rule, s in points.items():
        for split, clients in SPLITS.items():
            runs.append({**base, "rule": rule, "split": split, **metrics(s, y, periods, clients)})
        nl = without_longest(s, y)
        runs.append({**base, "rule": rule, "split": "C2-C5 without longest attack",
                     **basic(nl[test], y[test])})
    st_rows, ch_rows = [], []
    feats = np.array(d["features"])
    for k in stages:
        s = window_scores_to_points(r99[k], n, WINDOW, EVAL_STRIDE)
        st_rows.append({**base, "stage": k, "threshold": t99[k],
                        "threshold_vs_plant": t99[k] / t99["plant"], **basic(s[test], y[test])})
        fa = (s > 1) & (y == 0) & test
        top = window_scores_to_points(out["top"][k].astype(float), n, WINDOW, EVAL_STRIDE)[fa]
        for ch, cnt in pd.Series(feats[top.astype(int)]).value_counts().items():
            ch_rows.append({**base, "stage": k, "channel": ch, "false_alarm_s": int(cnt),
                            "share_of_stage": cnt / fa.sum()})
    return runs, st_rows, ch_rows, points


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--gates", nargs="+", default=["plant", "stage"], choices=["plant", "stage"])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS,
                   help="folder with the centralized diffc_seed<k>.pt files")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    files = {s: a.weights_dir / f"diffc_seed{s}.pt" for s in a.seeds}
    missing = [str(f) for f in files.values() if not f.is_file()]
    if missing:
        p.error(f"no centralized weights: {missing}")
    if a.threads:
        torch.set_num_threads(a.threads)
        if os.environ.get("OMP_NUM_THREADS") != str(a.threads):
            print(f"WARNING: set OMP_NUM_THREADS={a.threads} for reproducible numbers", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    print("Loading and preprocessing SWaT ...", flush=True)
    d = data_for("diffc", prepare_swat(a.raw_dir), rule="S2")
    feats = list(d["features"])
    groups = {c["name"]: [feats.index(f) for f in c["features"]] for c in split_clients_by_stage(d)}
    periods = np.empty(len(d["attack"]), dtype="<U2")
    for k, (s, e) in enumerate(attack_bounds(d["attack_timestamps"], 5), start=1):
        periods[s:e] = f"C{k}"
    train_w, val_w = make_windows(d["train"]), make_windows(d["val"], stride=EVAL_STRIDE)
    runs, stages, channels = [], [], []
    for seed, file in files.items():
        for gate in a.gates:
            print(f"== seed {seed}, fine-tuning gate: {gate}", flush=True)
            net = ConvAE(n_features=len(feats), window=WINDOW)
            net.load_state_dict(torch.load(file, map_location="cpu"))
            val_err = np.full((len(d["val"]), len(feats)), np.nan)
            val_err[WINDOW - 1:] = sensor_errors(net, val_w, device=a.device)
            out = stream_by_stage(net, d["attack"], val_err, train_w, groups, gate, seed=seed,
                                  device=a.device, verbose=True)
            r, s, c, points = evaluate_stream(out, d, periods, gate, seed)
            runs += r
            stages += s
            channels += c
            np.savez_compressed(a.out / f"scores_{gate}_seed{seed}.npz",
                                labels=d["attack_labels"], periods=periods,
                                **{k.replace(" ", "_"): v.astype(np.float32) for k, v in points.items()},
                                **{f"stage_{k}": v.astype(np.float32)
                                   for k, v in stage_ratios(out, 99.0)[0].items()})
            pd.DataFrame(out["updates"]).to_csv(a.out / f"updates_{gate}_seed{seed}.csv", index=False)
            pd.DataFrame(runs).to_csv(a.out / "runs.csv", index=False)
            pd.DataFrame(stages).to_csv(a.out / "stages.csv", index=False)
            pd.DataFrame(channels).to_csv(a.out / "alarm_channels.csv", index=False)
    runs, stages, channels = map(pd.DataFrame, (runs, stages, channels))
    pd.set_option("display.width", 200)
    show = runs[runs.split.isin(["C2-C5 (test)", "C2-C5 without longest attack"])]
    print("\nPlant alarm, C2-C5 (mean over seeds)")
    print(show.groupby(["split", "gate", "rule"], sort=False)[["raw_f1", "recall", "fpr", "attacks"]]
          .mean().round(3).to_string())
    print("\nEach stage alone, C2-C5, p99 (threshold_vs_plant: stage threshold / plant threshold)")
    print(stages.groupby(["gate", "stage"], sort=False)[["threshold_vs_plant", "fpr", "recall"]]
          .mean().round(3).to_string())
    print("\nSensors behind each stage's false alarms (top 3)")
    print(channels.groupby(["gate", "stage", "channel"], sort=False).false_alarm_s.mean()
          .sort_values(ascending=False).groupby(["gate", "stage"]).head(3).sort_index(
              level=["gate", "stage"], sort_remaining=False).round(0).to_string())
    print(f"\nSaved in {a.out}", flush=True)


if __name__ == "__main__":
    main()
