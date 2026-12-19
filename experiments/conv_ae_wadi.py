"""Centralized version 2 on WADI.A1, frozen: a second generalization test (SWaT -> similar plant).

Nothing is tuned on WADI. The recipe is the one fixed in ``conv_ae_central_dev/NOTES.md``
("Selected setup for version 2") and used unchanged on HAI: window 60 s, lag-10 differences
for every continuous channel (D1) kept only where the channel moves in >= 1% of normal
training seconds (D1m), ConvAE + SWA trained 20 epochs on train windows (stride 10),
per-channel errors, median floor c = 0.3, max over channels, no smoothing, online
fine-tuning while streaming the attack file. One client, W1 = the whole attack file.

Data: ``python -m src.data_loaders.wadi`` (labels from iTrust's attack_description.xlsx).

    python -m experiments.conv_ae_wadi --seeds 0 1 2
    python -m experiments.conv_ae_wadi --seeds 0 1 2 --drift-ks 0.5 --tag _drift --save-scores

The first run kept every channel (``--keep-all`` in the loader, results in ``all_channels/``);
see ``conv_ae_wadi/NOTES.md`` for why 2B_AIT_002_PV is now excluded.

``--diff-rule S2`` runs the diffc S2 + SWA recipe instead (the SWaT model chosen on 19 Dec,
``CONV_AE.md`` / Part 8.6): lag-10 differences only for measured tank levels and flows, all raw
channels, ConvAE + SWA, psb at bar strength 0.25, NO median floor and NO D1m. On SWaT, S2 picks
LIT/FIT by tag name; the WADI equivalent ``WADI_S2`` below was mapped by hand (domain knowledge)
and fixed before any S2 run on WADI. Outputs get ``_S2`` in their names.

    python -m experiments.conv_ae_wadi --diff-rule S2 --seeds 0 1 2

Each runs file has three rows: ``model``, ``rule`` (``src.eval.constant_rule``: alarm when a
channel that never changed in normal data changes) and ``model+rule`` (alarm if either fires).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_central_dev import FLOOR_C, get_weights, pick_channels
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_winners import metrics
from src.data_loaders.channel_profile import diff_rule_channels, frame
from src.data_loaders.clients import points_from_clients
from src.data_loaders.differences import LAG
from src.data_loaders.hai import add_differences_hai
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.data_loaders.wadi import ATTACKS
from src.eval.adaptive import ratio_to_threshold
from src.eval.constant_rule import as_scores, combine, constant_rule_alarms, fit_constant_rule
from src.eval.recovery import alarms
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

OUT = Path("experiments/conv_ae_wadi")

# S2 on WADI, fixed 19 Dec 2026 before any S2 run on WADI: every MEASURED tank level and flow
# (process values, _PV). Levels: level transmitters (LT). Flows: flow transmitters (FIT) and the
# measured flow of each consumer-line flow controller (FIC ..._PV). Controller outputs (_CO),
# setpoints (_SP), totalisers (FQ) and actuators get no difference channel, as on SWaT.
WADI_S2 = ("1_LT_001_PV", "2_LT_001_PV", "2_LT_002_PV", "3_LT_001_PV",
           "1_FIT_001_PV", "2_FIT_001_PV", "2_FIT_002_PV", "2_FIT_003_PV", "3_FIT_001_PV",
           "2_FIC_101_PV", "2_FIC_201_PV", "2_FIC_301_PV", "2_FIC_401_PV", "2_FIC_501_PV",
           "2_FIC_601_PV")


def drifting(train, val, ks_max: float, n: int = 100_000, seed: int = 0) -> np.ndarray:
    """Columns whose two-sample K-S statistic between train and validation (normal data only,
    ``n`` random rows of each) is above ``ks_max``. No attack data is read."""
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(seed)
    it = rng.choice(len(train), min(n, len(train)), replace=False)
    iv = rng.choice(len(val), min(n, len(val)), replace=False)
    ks = np.array([ks_2samp(train[it, i], val[iv, i]).statistic for i in range(train.shape[1])])
    return np.flatnonzero(ks > ks_max)


def load(npz, drift_ks: float | None = None, diff_rule: str = "D1m") -> dict:
    """Cached arrays (constant-in-train channels already dropped) plus D1 differences.
    ``drift_ks``: also drop raw channels that drift between train and validation (and so get
    no difference channel either)."""
    z = np.load(npz)
    keep = np.arange(z["train"].shape[1])
    if drift_ks is not None:
        drop = drifting(z["train"], z["val"], drift_ks)
        print(f"drift check (K-S > {drift_ks}): dropping {[str(z['features'][i]) for i in drop]}", flush=True)
        keep = np.setdiff1d(keep, drop)
    d = {"features": [str(z["features"][i]) for i in keep], "test_names": ["wadi"], "attack_labels": z["labels"]}
    for k in ("train", "val", "attack"):
        d[k] = z[k][:, keep]
        d[f"{k}_segments"], d[f"{k}_timestamps"] = z[f"{k}_segments"], z[f"{k}_timestamps"]
    if diff_rule == "S2":
        missing = [c for c in WADI_S2 if c not in d["features"]]
        if missing:
            raise SystemExit(f"S2 channels missing from the data: {missing}")
        return add_differences_hai(d, LAG, only=list(WADI_S2))
    return add_differences_hai(d, LAG, only=diff_rule_channels(frame(d, "train"), "D1"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--npz", default="data/processed/wadi_scaled.npz")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--drift-ks", type=float, default=None, help="drop channels with train-vs-val K-S above this")
    p.add_argument("--tag", default="", help="suffix for runs / attacks / weights / scores files")
    p.add_argument("--save-scores", action="store_true", help="save per-second scores and labels (.npz)")
    p.add_argument("--diff-rule", choices=["D1m", "S2"], default="D1m",
                   help="D1m = version 2 (default); S2 = diffc S2 + SWA, no floor")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    (a.out / "outputs").mkdir(parents=True, exist_ok=True)
    if a.diff_rule == "S2":
        a.tag = "_S2" + a.tag
    d = load(a.npz, a.drift_ks, a.diff_rule)
    cols = pick_channels(d, "D1m") if a.diff_rule == "D1m" else np.arange(len(d["features"]))
    feats = np.array(d["features"])[cols]
    n_diff = sum(f.startswith(f"d{LAG}_") for f in feats)
    print(f"wadi {a.diff_rule}: {len(cols)} channels ({len(cols) - n_diff} raw + {n_diff} differences)", flush=True)
    train, val, attack = (d[k][:, cols] for k in ("train", "val", "attack"))
    client = {"name": "W1", "attack": attack, "attack_labels": d["attack_labels"]}
    starts = np.flatnonzero(np.diff(np.r_[0, d["attack_labels"].astype(int), 0]) == 1)
    windows = lambda x: make_windows(x, WINDOW, TRAIN_STRIDE)          # noqa: E731  one segment
    # label-free rule beside the model: channels constant in all normal data must stay constant
    z = np.load(a.npz)
    const = [str(n) for n in z["constant_features"]]
    rule = fit_constant_rule(z["constant_train"], z["constant_val"], const)
    fired, _ = constant_rule_alarms(z["constant_attack"][:, [const.index(n) for n in rule["names"]]], rule)
    print(f"constant rule watches {len(rule['names'])} channels; fires on {int(fired.sum())} s", flush=True)
    for seed in a.seeds:
        path = a.out / f"runs_wadi{a.tag}_seed{seed}.csv"
        if path.exists():
            continue
        net = ConvAE(n_features=len(cols), window=WINDOW)
        wname = f"wadi_D1m{a.tag}_seed{seed}.pt" if a.diff_rule == "D1m" else f"wadi{a.tag}_seed{seed}.pt"
        net.load_state_dict(get_weights(a.out / "outputs" / wname, train, windows, seed))
        val_err = np.full((len(val), len(cols)), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(net, make_windows(val, WINDOW, EVAL_STRIDE), device="cpu")
        floor = median_floor(plant_floor(val_err, FLOOR_C)) if a.diff_rule == "D1m" else nullcontext()
        with floor:
            o = stream_scores(net, [attack], val_err, seed=seed, device="cpu", verbose=False,
                              train_windows=windows(train), return_top=True)
        s, y, g = points_from_clients([ratio_to_threshold(o["scores"][0], o["thresholds"][0])], [client])
        top = pd.Series(feats[o["top"][0][o["scores"][0] > o["factor"]]]).value_counts().head(5)
        row = {"data": "wadi", "diff_rule": a.diff_rule, "seed": seed, "factor": o["factor"],
               "top_alarm_channels": " ".join(f"{n}:{v}" for n, v in top.items()),
               **metrics(s, y, g, ["W1"])}
        rows = [{"scorer": "model", **row}]
        for name, sc in (("rule", as_scores(fired)), ("model+rule", combine(s, fired))):
            rows.append({"scorer": name, "data": "wadi", "seed": seed, **metrics(sc, y, g, ["W1"])})
        pd.DataFrame(rows).to_csv(path, index=False)
        if a.save_scores:
            np.savez_compressed(a.out / f"scores_wadi{a.tag}_seed{seed}.npz", scores=s, labels=y)
        al, yy = alarms(s), y.astype(int)
        e = np.flatnonzero(np.diff(np.r_[0, yy, 0]))
        att = [{"seed": seed, "attack": aid, "start_s": b, "length_s": f - b, "alarmed_s": int(al[b:f].sum()),
                "first_alarm_s": (int(np.flatnonzero(al[b:f])[0]) if al[b:f].any() else np.nan)}
               for aid, b, f in zip([x[0] for x in ATTACKS], e[::2], e[1::2])]
        assert len(att) == len(ATTACKS) == len(starts)
        pd.DataFrame(att).to_csv(a.out / f"attacks_wadi{a.tag}_seed{seed}.csv", index=False)
        print(f"  seed {seed}: F1 {row['raw_f1']:.3f} P {row['precision']:.3f} R {row['recall']:.3f} "
              f"FPR {row['fpr']:.2%} AUROC {row['auroc']:.3f} AUPRC {row['auprc']:.3f} eTaPR F1 {row['etapr_f1']} "
              f"attacks {row['attacks']}/{row['n_attacks']} false events/day {row['false_events_per_day']:.1f}",
              flush=True)
        r = rows[2]
        print(f"  seed {seed} model+rule: F1 {r['raw_f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} "
              f"FPR {r['fpr']:.2%} attacks {r['attacks']}/{r['n_attacks']} false events/day "
              f"{r['false_events_per_day']:.1f}", flush=True)


if __name__ == "__main__":
    main()
