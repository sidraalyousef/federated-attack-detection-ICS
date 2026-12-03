"""Stream the test data in time order with the psb alarm rule and online fine-tuning.

Alarm rule ("psb", ``src.eval.adaptive``): each sensor's error divided by its own
median over the past 24 h and by its own bar (bar strength 0.25); the score is
the largest ratio, and an alarm fires when it is above the 99th percentile of the
same score on validation.

Online fine-tuning (a label-free version of DAICS, Abdelaty et al. 2021): every
``update_every`` seconds the model is fine-tuned on that block's windows that
stayed **below** the threshold ("pseudo-normal"), mixed with an equal number of
the original training windows (replay, so it doesn't forget normal behaviour).

No look-ahead: every window is scored by the model *before* it is fine-tuned on
that window's block, and the rolling medians only use earlier seconds.

Known risk (say so in the report): if an attack is slow or long enough to stay
under the threshold, the model can learn it as normal.

    val_err = sensor errors of the validation windows, per second (seconds x sensors)
    out = stream_scores(model, [c["attack"] for c in clients], val_err,
                        train_windows=make_windows(d["train"]), finetune=True)
    ratios = [ratio_to_threshold(s, t) for s, t in zip(out["scores"], out["thresholds"])]
    scores, labels, groups = points_from_clients(ratios, clients)
    evaluate_groups(scores, labels, groups, 1.0)
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from torch import nn

from src.data_loaders.preprocessing import TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import DAY_S, fit_sensor_bars, per_sensor_dynamic_scores
from src.eval.metrics import threshold_from_normal

from .conv_ae import sensor_errors, train_ae

BAR_STRENGTH = 0.25


def stream_scores(model: nn.Module, series: Sequence[np.ndarray], val_points: np.ndarray, *,
                  train_windows: np.ndarray | None = None, finetune: bool = True,
                  bar_strength: float = BAR_STRENGTH, window: int = WINDOW,
                  threshold_window: int = DAY_S, q: float = 99.0,
                  update_every: int = 6 * 3_600, finetune_epochs: int = 3,
                  finetune_lr: float = 1e-4, finetune_stride: int = TRAIN_STRIDE,
                  min_update: int = 200, batch_size: int = 256, seed: int = 0,
                  device=None, verbose: bool = True, on_update=None) -> dict:
    """Score consecutive 2-D series (e.g. each client's attack data, in time order).

    Args:
        series: 2-D arrays ``(seconds, sensors)``, consecutive in time. The model
            and the rolling-median history carry over from one to the next.
        val_points: per-sensor validation errors of the starting model,
            ``(seconds, sensors)`` (NaN rows allowed). They set the bars and the
            fixed threshold, and warm-start each sensor's rolling median.
        train_windows: training windows for replay. Required if ``finetune``.
        finetune: online fine-tuning on pseudo-normal windows (default on, as in
            both of our models). If False, the weights are never updated.
        bar_strength: 0 = one shared bar for all sensors, 1 = fully per-sensor
            bars; 0.25 is what we use.
        q: percentile of the validation score used as the alarm threshold.
        on_update: optional callback, called with each block's log row as soon
            as the block is done (for live tracking). Does not change scoring.

    Returns ``{"scores", "thresholds"}`` (one array of window scores and one of
    window thresholds per series, aligned with ``make_windows(x, window, 1)``),
    plus ``"factor"`` (the fixed threshold), ``"val_scores"`` (the validation
    score per second it was fitted on, NaN warm-up rows removed) and
    ``"updates"`` (one log row per block).
    """
    if finetune and train_windows is None:
        raise ValueError("finetune=True needs train_windows for replay")
    rng = np.random.default_rng(seed)
    history = np.asarray(val_points, dtype=float)
    if history.ndim != 2:
        raise ValueError("val_points must be 2-D per-sensor errors (seconds, sensors)")
    history = history[~np.isnan(history).all(axis=1)]
    bars = fit_sensor_bars(history, threshold_window, q, strength=bar_strength) if bar_strength > 0 else None
    val_scores = per_sensor_dynamic_scores(history, None, threshold_window, bars=bars)
    factor = threshold_from_normal(val_scores, q=q)        # fixed threshold on the ratio score
    scores_out, thr_out, updates = [], [], []

    for k, x in enumerate(series):
        w = make_windows(x, window, 1)
        s_all = np.empty(len(w))
        for a in range(0, len(w), update_every):
            b = min(a + update_every, len(w))
            e = sensor_errors(model, w[a:b], device=device)           # model before this block's update
            s = per_sensor_dynamic_scores(e, history, threshold_window, bars=bars)
            history = np.vstack([history, e])[-threshold_window:]
            s_all[a:b] = s

            row = {"series": k, "start": a, "end": b, "alarm_rate": float(np.nanmean(s > factor))}
            if finetune:
                calm = a + np.flatnonzero(s < factor)                 # pseudo-normal windows (NaN -> False)
                calm = calm[::finetune_stride]
                row["n_finetune"] = len(calm)
                if len(calm) >= min_update:
                    n_replay = min(len(calm), len(train_windows))
                    replay = np.sort(rng.choice(len(train_windows), size=n_replay, replace=False))
                    batch = np.concatenate([w[calm], train_windows[replay]])
                    train_ae(model, batch, epochs=finetune_epochs, batch_size=batch_size,
                             lr=finetune_lr, device=device, seed=int(rng.integers(1 << 31)),
                             verbose=False)
                    row["updated"] = True
                else:
                    row["updated"] = False
            updates.append(row)
            if on_update is not None:
                on_update(row)
            if verbose:
                extra = (f", fine-tuned on {row['n_finetune']} windows"
                         if finetune and row.get("updated") else "")
                print(f"  series {k} seconds {a:>6}-{b:<6} alarms {row['alarm_rate']:.1%}{extra}",
                      flush=True)
        scores_out.append(s_all)
        thr_out.append(np.full(len(w), factor))
    return {"scores": scores_out, "thresholds": thr_out, "factor": factor,
            "val_scores": val_scores, "updates": updates}
