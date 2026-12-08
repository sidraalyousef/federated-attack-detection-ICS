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

Safer fine-tuning (``safe_ft``, ``RESULTS_safe_ft.md``) adds three guards, all of
them using only what is known at update time:

1. margin: a window is a candidate only if its score < ``margin`` x threshold;
2. alarm guard + embargo: candidates within ``guard_s`` seconds of any alarm
   seen so far are dropped, and the last ``guard_s`` seconds of each block are
   held back (an alarm may still follow) and re-checked at the next update;
3. block skip: no update if more than ``max_alarm_rate`` of the block's
   windows are in alarm (the previous model stays).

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
from src.eval import transient as tr
from src.eval.adaptive import (DAY_S, fit_sensor_bars, max_ratio, per_sensor_dynamic_scores,
                               per_sensor_ratios, top_channel)
from src.eval.metrics import threshold_from_normal

from .conv_ae import sensor_errors, train_ae

BAR_STRENGTH = 0.25
# Safer fine-tuning guards; fixed before any result (do not tune).
SAFE_FT = {"margin": 0.8, "guard_s": 1_800, "max_alarm_rate": 0.05}


def _near_alarm(t: np.ndarray, alarm_t: np.ndarray, guard_s: int) -> np.ndarray:
    """True where a time in ``t`` is within ``guard_s`` of a time in sorted ``alarm_t``."""
    if len(alarm_t) == 0 or len(t) == 0:
        return np.zeros(len(t), dtype=bool)
    pos = np.searchsorted(alarm_t, t)
    after = np.abs(alarm_t[np.minimum(pos, len(alarm_t) - 1)] - t)
    before = np.abs(t - alarm_t[np.maximum(pos - 1, 0)])
    return np.minimum(after, before) <= guard_s


def stream_scores(model: nn.Module, series: Sequence[np.ndarray], val_points: np.ndarray, *,
                  train_windows: np.ndarray | None = None, finetune: bool = True,
                  bar_strength: float = BAR_STRENGTH, window: int = WINDOW,
                  threshold_window: int = DAY_S, q: float = 99.0,
                  update_every: int = 6 * 3_600, finetune_epochs: int = 3,
                  finetune_lr: float = 1e-4, finetune_stride: int = TRAIN_STRIDE,
                  min_update: int = 200, batch_size: int = 256, seed: int = 0,
                  device=None, verbose: bool = True, on_update=None,
                  transient: dict | None = None, return_top: bool = False,
                  safe_ft: dict | None = None) -> dict:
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
        transient: optional transient bars (``src.eval.transient``):
            ``{"val_events": {actuator: seconds of val_points}, "events": [one
            such dict per series, in that series' own seconds, negative = before
            it]}`` plus optional ``"params"`` (``h``, ``lift``, ``min_events``,
            ``min_seconds``). Links and both bars are learned on ``val_points``
            and stay fixed; the alarm level is recomputed with them. Switch
            events come from the raw stream, so there is no look-ahead.
            ``None`` (default) gives exactly the plain psb scores.
        return_top: also return ``"top"``: per series, the channel index that set
            each window's score (-1 if undefined).
        safe_ft: optional fine-tuning guards, ``{"margin", "guard_s",
            "max_alarm_rate"}`` (missing keys from ``SAFE_FT``; pass ``{}`` for
            the defaults). Time is the window's start second, counted across
            the series (they are consecutive). Candidates held back by the
            embargo carry over to the next update, also into the next series;
            a skipped block drops its candidates. ``None`` (default) gives
            exactly the plain fine-tuning. Each log row then also has
            ``n_carried`` (held from the last block), ``n_below`` (score <
            threshold), ``n_margin``, ``n_guard`` (after the alarm guard),
            ``n_held`` (embargoed to the next update), ``n_ready`` and
            ``skipped`` ("" / "alarm_rate" / "too_few"); ``out["ft_windows"]``
            has the global start seconds of the windows used, per update.

    Returns ``{"scores", "thresholds"}`` (one array of window scores and one of
    window thresholds per series, aligned with ``make_windows(x, window, 1)``),
    plus ``"factor"`` (the fixed threshold), ``"val_scores"`` (the validation
    score per second it was fitted on, NaN warm-up rows removed) and
    ``"updates"`` (one log row per block). With ``transient``, also
    ``"transient"`` (what ``transient.fit`` learned, plus ``"masks"``: one
    per-window ``(windows, channels)`` mask per series).
    """
    if finetune and train_windows is None:
        raise ValueError("finetune=True needs train_windows for replay")
    rng = np.random.default_rng(seed)
    history = np.asarray(val_points, dtype=float)
    if history.ndim != 2:
        raise ValueError("val_points must be 2-D per-sensor errors (seconds, sensors)")
    history = history[~np.isnan(history).all(axis=1)]
    tinfo = None
    if transient is None:
        bars = fit_sensor_bars(history, threshold_window, q, strength=bar_strength) if bar_strength > 0 else None
        val_scores = per_sensor_dynamic_scores(history, None, threshold_window, bars=bars)
    else:
        params = dict(transient.get("params", {}))
        tinfo = tr.fit(val_points, transient["val_events"], strength=bar_strength, window=window,
                       threshold_window=threshold_window, q=q, **params)
        if len(transient["events"]) != len(series):
            raise ValueError("transient['events'] needs one dict per series")
        val_bars = tr.bars_per_second(tinfo["val_mask"], tinfo["bar_steady"], tinfo["bar_trans"])
        val_scores = per_sensor_dynamic_scores(history, None, threshold_window, bars=val_bars)
        tinfo["masks"] = []
    factor = threshold_from_normal(val_scores, q=q)        # fixed threshold on the ratio score
    scores_out, thr_out, top_out, updates = [], [], [], []
    if safe_ft is not None:
        sf = {**SAFE_FT, **safe_ft}
        guard = int(sf["guard_s"])
        alarm_t = np.empty(0, dtype=np.int64)      # start seconds of every alarm window so far
        pend_t = np.empty(0, dtype=np.int64)       # embargoed candidates: time, score, window
        pend_s = np.empty(0)
        pend_w = None
        ft_windows = []
    t0 = 0                                         # global second of this series' first window

    for k, x in enumerate(series):
        w = make_windows(x, window, 1)
        s_all = np.empty(len(w))
        top_all = np.full(len(w), -1, dtype=np.int64)
        if tinfo is not None:
            m_sec = tr.transient_mask(transient["events"][k], tinfo["links"], len(x),
                                      history.shape[1], window, tinfo["h"])
            m_win = tr.window_mask(m_sec, window)
            tinfo["masks"].append(m_win)
        for a in range(0, len(w), update_every):
            b = min(a + update_every, len(w))
            e = sensor_errors(model, w[a:b], device=device)           # model before this block's update
            blk_bars = bars if tinfo is None else tr.bars_per_second(
                m_win[a:b], tinfo["bar_steady"], tinfo["bar_trans"])
            r = per_sensor_ratios(e, history, threshold_window, bars=blk_bars)
            s = max_ratio(r)
            if return_top:
                top_all[a:b] = top_channel(r)
            history = np.vstack([history, e])[-threshold_window:]
            s_all[a:b] = s

            row = {"series": k, "start": a, "end": b, "alarm_rate": float(np.nanmean(s > factor))}
            if finetune and safe_ft is not None:
                t_blk = t0 + np.arange(a, b)
                alarm_t = np.concatenate([alarm_t, t_blk[s > factor]])     # sorted: time order
                c_t = np.concatenate([pend_t, t_blk])
                c_s = np.concatenate([pend_s, s])
                c_w = w[a:b] if pend_w is None else np.concatenate([pend_w, w[a:b]])
                below = c_s < factor                                      # NaN -> False
                marg = c_s < sf["margin"] * factor
                ok = marg & ~_near_alarm(c_t, alarm_t, guard)
                held = ok & (c_t >= t0 + b - guard)
                ready = np.flatnonzero(ok & ~held)[::finetune_stride]
                row.update(n_carried=len(pend_t), n_below=int(below.sum()), n_margin=int(marg.sum()),
                           n_guard=int(ok.sum()), n_held=int(held.sum()),
                           n_ready=int((ok & ~held).sum()), n_finetune=len(ready))
                if row["alarm_rate"] > sf["max_alarm_rate"]:
                    row.update(updated=False, skipped="alarm_rate")
                    pend_t, pend_s, pend_w = pend_t[:0], pend_s[:0], None
                else:
                    keep = np.flatnonzero(held)
                    pend_t, pend_s, pend_w = c_t[keep], c_s[keep], c_w[keep].copy()
                    if len(ready) >= min_update:
                        n_replay = min(len(ready), len(train_windows))
                        replay = np.sort(rng.choice(len(train_windows), size=n_replay, replace=False))
                        batch = np.concatenate([c_w[ready], train_windows[replay]])
                        train_ae(model, batch, epochs=finetune_epochs, batch_size=batch_size,
                                 lr=finetune_lr, device=device, seed=int(rng.integers(1 << 31)),
                                 verbose=False)
                        row.update(updated=True, skipped="")
                        ft_windows.append(c_t[ready])
                    else:
                        row.update(updated=False, skipped="too_few")
            elif finetune:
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
        top_out.append(top_all)
        t0 += len(x)
    out = {"scores": scores_out, "thresholds": thr_out, "factor": factor,
           "val_scores": val_scores, "updates": updates}
    if finetune and safe_ft is not None:
        out["ft_windows"] = ft_windows
    if return_top:
        out["top"] = top_out
    if tinfo is not None:
        out["transient"] = tinfo
    return out
