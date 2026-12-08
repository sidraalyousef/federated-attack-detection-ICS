"""Safer online fine-tuning for the ConvAE winners: poisoning test, per-attack check, decision.

Stages (run from the repo root):

    python -m experiments.conv_ae_safe_ft --stage poison   # synthetic slow ramps on C4
    python -m experiments.conv_ae_safe_ft --stage report   # tables, decision, poison summary

Streaming of the real data is done by ``experiments.conv_ae_winners`` with
``--safe-ft --no-ft --out experiments/conv_ae_winners/outputs/safe_ft`` (variants
``<model>`` = plain FT, ``<model>_sft`` = safe FT, ``<model>_noft`` = no FT).
All outputs go to ``experiments/conv_ae_winners/outputs/safe_ft/`` (gitignored).

Poisoning test (revised to fit C4, which is only 11.2 h long; see RESULTS_safe_ft.md):
5 ``continuous`` channels (``channel_profile``, name-free) drawn with seed 0; one ramp
per run, added to the scaled C4 data before any difference channel is made: 0 at
1 h into C4, rising linearly to +3 train std at 5 h, held to the end of C4. The
stream runs C1-C4 as in the real runs (C4's first update is at 6 h, 1 h into the
hold). Each injected run has a clean twin (same model, seed and mode, no ramp).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.conv_ae_winners import SPLITS, data_for, get_model
from src.data_loaders.channel_profile import frame, infer_kinds
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, WINDOW, make_windows, prepare_swat
from src.eval.adaptive import ratio_to_threshold
from src.eval.recovery import attacks
from src.models import online, sensor_errors
from src.models.online import SAFE_FT, stream_scores

OUT = Path("experiments/conv_ae_winners/outputs/safe_ft")
WEIGHTS = Path("experiments/conv_ae_winners/outputs/generic/weights")
MODELS = ["psb", "diffc"]
MODES = {"ft": "", "sft": "_sft", "noft": "_noft"}
# poisoning test, seconds from the start of C4 (fixed before any poisoning result)
N_CHANNELS, CHANNEL_SEED = 5, 0
RAMP_START, RAMP_END, AMP = 3_600, 5 * 3_600, 3.0
UPDATE_AT = 6 * 3_600          # C4's first fine-tuning update (blocks restart per client)
PEAK_DROP = 0.20               # FT "learned" an attack if its peak is > 20% below no-FT


# --------------------------------------------------------------------------
# Poisoning test
# --------------------------------------------------------------------------
def poison_channels(d0: dict) -> list[str]:
    kinds = infer_kinds(frame(d0, "train"))
    cont = sorted(c for c, k in kinds.items() if k == "continuous")
    return list(np.random.default_rng(CHANNEL_SEED).choice(cont, N_CHANNELS, replace=False))


def ramp(n: int) -> np.ndarray:
    t = np.arange(n)
    return np.clip((t - RAMP_START) / (RAMP_END - RAMP_START), 0.0, 1.0)


def inject(d0: dict, channel: str | None) -> dict:
    """Copy of ``d0`` with the ramp added to ``channel`` in C4's attack rows (scaled units)."""
    if channel is None:
        return d0
    d = dict(d0)
    d["attack"] = np.array(d0["attack"], copy=True)
    s, e = split_clients(d0, 5)[3]["attack_rows"]
    j = list(d0["features"]).index(channel)
    std = float(np.asarray(d0["train"])[:, j].std())
    d["attack"][s:e, j] += (AMP * std * ramp(e - s)).astype(d["attack"].dtype)
    return d


def stream_c4(model: str, d: dict, seed: int, mode: str, cols: dict, args) -> dict:
    """Stream C1-C4; returns C4's per-second score (/ alarm level), top channel and, per
    ``cols`` entry (name -> channel indices), the largest of those channels' ratios
    (/ alarm level), plus the update log."""
    clients = split_clients(d, 5)[:4]
    train_w = make_windows(d["train"])
    net = get_model(model, d, train_w, seed, args)
    val_err = np.full((len(d["val"]), d["train"].shape[1]), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, make_windows(d["val"], stride=EVAL_STRIDE),
                                         device=args.device)
    own = []                                   # ratios of the watched channels, block by block
    flat = sorted({i for v in cols.values() for i in v})
    real_max = online.max_ratio

    def spy(r):
        own.append(np.asarray(r, float)[:, flat])
        return real_max(r)
    online.max_ratio = spy                     # read-only tap: the score is unchanged
    try:
        out = stream_scores(copy.deepcopy(net), [c["attack"] for c in clients], val_err,
                            train_windows=train_w, finetune=mode != "noft", seed=seed,
                            device=args.device, verbose=False, return_top=True,
                            safe_ft=dict(SAFE_FT) if mode == "sft" else None)
    finally:
        online.max_ratio = real_max
    n4 = len(out["scores"][3])
    own = np.concatenate(own)[-n4:]
    c4 = [clients[3]]
    f = out["factor"]
    res = {"updates": [u for u in out["updates"] if u["series"] == 3]}
    res["score"], _, _ = points_from_clients(
        [ratio_to_threshold(out["scores"][3], out["thresholds"][3])], c4)
    res["top"], _, _ = points_from_clients([out["top"][3].astype(float)], c4)
    for name, idx in cols.items():
        o = own[:, [flat.index(i) for i in idx]]
        o = np.where(np.isnan(o).all(axis=1), np.nan, np.nanmax(np.nan_to_num(o, nan=-np.inf), axis=1))
        res["own_" + name], _, _ = points_from_clients([o / f], c4)
    return res


def stage_poison(args) -> None:
    print("Loading and preprocessing SWaT ...", flush=True)
    d0 = prepare_swat(args.raw_dir)
    chans = poison_channels(d0)
    print("poison channels:", chans, flush=True)
    wargs = SimpleNamespace(out=args.out, weights_dir=WEIGHTS, epochs=20, device=args.device)
    (args.out / "poison").mkdir(parents=True, exist_ok=True)
    targets = [None] + chans if args.channels is None else [None if c == "clean" else c
                                                            for c in args.channels]
    for model in args.models:
        for ch in targets:
            d = data_for(model, inject(d0, ch))
            feats = list(d["features"])
            name = "clean" if ch is None else ch
            cols = {c: [feats.index(c)] + [i for i, f in enumerate(feats) if f.endswith("_" + c)]
                    for c in (chans if ch is None else [ch])}
            for seed in args.seeds:
                for mode in args.modes:
                    path = args.out / "poison" / f"{model}{MODES[mode]}_seed{seed}_{name}.npz"
                    if path.exists():
                        continue
                    r = stream_c4(model, d, seed, mode, cols, wargs)
                    np.savez_compressed(path, features=np.array(feats, dtype=str),
                                        cols=json.dumps(cols), updates=json.dumps(r["updates"]),
                                        **{k: v.astype(np.float32) for k, v in r.items()
                                           if k != "updates"})
                    print(f"  {path.name} done", flush=True)


def poison_table(out: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((out / "poison").glob("*.npz")):
        stem = path.stem
        if stem.endswith("_clean"):
            continue
        base, ch = stem.rsplit("_seed", 1)
        seed, ch = ch.split("_", 1)
        model, mode = base, "ft"
        for m, suf in MODES.items():
            if suf and base.endswith(suf):
                model, mode = base[: -len(suf)], m
        clean = path.with_name(f"{base}_seed{seed}_clean.npz")
        if not clean.exists():
            continue
        z, zc = np.load(path), np.load(clean)
        n = len(z["score"])
        t = np.arange(n)
        cols = json.loads(str(z["cols"]))[ch]
        a = np.nan_to_num(z["score"]) > 1.0
        ac = np.nan_to_num(zc["score"]) > 1.0
        mine = a & np.isin(z["top"], cols)
        win = t >= RAMP_START
        hit = np.flatnonzero(mine & win)
        pre = (t >= RAMP_END) & (t < UPDATE_AT)
        post = t >= UPDATE_AT
        upd = json.loads(str(z["updates"]))
        rows.append({
            "model": model, "mode": mode, "seed": int(seed), "channel": ch,
            "detected": bool(hit.size), "delay_s": float(hit[0] - RAMP_START) if hit.size else np.nan,
            "extra_alarm_s": int((a & win).sum() - (ac & win).sum()),
            # the injected channel's own ratio (raw or its difference), / alarm level
            "own_hold_pre": float(np.nanmean(z["own_" + ch][pre])),
            "own_hold_post": float(np.nanmean(z["own_" + ch][post])),
            "own_clean_pre": float(np.nanmean(zc["own_" + ch][pre])),
            "own_clean_post": float(np.nanmean(zc["own_" + ch][post])),
            "score_hold_pre": float(np.nanmean(z["score"][pre])),
            "score_hold_post": float(np.nanmean(z["score"][post])),
            "score_clean_post": float(np.nanmean(zc["score"][post])),
            "alarm_frac_hold_post": float(a[post].mean()),
            "c4_update_used": int(upd[0].get("n_finetune", 0)) if upd and upd[0].get("updated") else 0,
            "c4_update_skipped": (upd[0].get("skipped", "") if upd else ""),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["own_post_over_pre"] = df.own_hold_post / df.own_hold_pre
    return df


# --------------------------------------------------------------------------
# Report: per-attack peaks, update log summary, decision
# --------------------------------------------------------------------------
def attack_peaks(out: Path, seeds) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for seed in seeds:
            z = {m: np.load(out / "scores" / f"{model}{suf}_seed{seed}.npz") for m, suf in MODES.items()}
            y, g = z["ft"]["labels"], z["ft"]["groups"]
            for k, (a, b) in enumerate(attacks(y, g), start=1):
                pk = {m: float(np.nanmax(z[m]["scores"][a:b])) for m in MODES}
                rows.append({"model": model, "seed": seed, "attack": k, "client": str(g[a]),
                             "start": int(a), "length_s": int(b - a),
                             **{f"peak_{m}": v for m, v in pk.items()}})
    df = pd.DataFrame(rows)
    df["ft_learned"] = df.peak_ft < (1 - PEAK_DROP) * df.peak_noft
    df["sft_learned"] = df.peak_sft < (1 - PEAK_DROP) * df.peak_noft
    for m in MODES:
        df[f"caught_{m}"] = df[f"peak_{m}"] > 1.0
    return df


def decide(runs: pd.DataFrame) -> pd.DataFrame:
    dev = runs[runs.split == "C1 (dev)"].groupby("model")[["raw_f1", "attacks", "false_events_per_day"]].mean()
    rows = []
    for m in MODELS:
        b, s = dev.loc[m], dev.loc[m + "_sft"]
        ok = {"f1": s.raw_f1 >= b.raw_f1 - 0.01, "attacks": s.attacks >= b.attacks,
              "false_events": s.false_events_per_day <= b.false_events_per_day * 1.10}
        rows.append({"model": m, "f1_base": b.raw_f1, "f1_sft": s.raw_f1,
                     "attacks_base": b.attacks, "attacks_sft": s.attacks,
                     "fe_day_base": b.false_events_per_day, "fe_day_sft": s.false_events_per_day,
                     **{f"pass_{k}": v for k, v in ok.items()}, "adopt": all(ok.values())})
    return pd.DataFrame(rows)


def stage_report(args) -> None:
    out = args.out
    pd.set_option("display.width", 250)
    runs = pd.read_csv(out / "runs.csv")
    show = ["raw_f1", "precision", "recall", "fpr", "auroc", "auprc", "attacks",
            "false_events_per_day", "median_delay_s"]
    print(runs.groupby(["split", "model"], sort=False)[show].mean().round(4).to_string())
    dec = decide(runs)
    dec.to_csv(out / "decision.csv", index=False)
    print("\nDecision (C1 dev, mean of seeds):\n", dec.round(4).to_string(index=False))

    upd = pd.read_csv(out / "updates.csv")
    upd = upd[~upd.model.str.endswith("_noft")]
    upd["skipped"] = upd.get("skipped", pd.Series("", index=upd.index)).fillna("")
    agg = upd.groupby(["model", "seed"]).agg(
        blocks=("updated", "size"), updated=("updated", "sum"),
        skip_alarm=("skipped", lambda s: (s == "alarm_rate").sum()),
        skip_few=("skipped", lambda s: (s == "too_few").sum()),
        windows_mean=("n_finetune", lambda s: s[upd.loc[s.index, "updated"].astype(bool)].mean()),
        windows_median=("n_finetune", lambda s: s[upd.loc[s.index, "updated"].astype(bool)].median()))
    agg.to_csv(out / "updates_summary.csv")
    print("\nUpdates per run:\n", agg.round(1).to_string())
    sft = upd[upd.model.str.endswith("_sft")]
    cnt = ["n_below", "n_margin", "n_guard", "n_held", "n_carried", "n_ready", "n_finetune"]
    print("\nSafe FT: mean candidates per block after each guard:\n",
          sft.groupby("model")[cnt].mean().round(0).to_string())
    plain = upd[~upd.model.str.endswith("_sft")]
    print("\nPlain FT: windows used per update (mean):",
          plain[plain.updated.astype(bool)].groupby("model").n_finetune.mean().round(0).to_dict())

    pk = attack_peaks(out, args.seeds)
    pk.to_csv(out / "attack_peaks.csv", index=False)
    by = pk.groupby(["model", "attack"]).agg(
        client=("client", "first"), length_s=("length_s", "first"),
        **{f"peak_{m}": (f"peak_{m}", "mean") for m in MODES},
        ft_learned=("ft_learned", "sum"), sft_learned=("sft_learned", "sum"))
    print("\nAttacks where plain FT lowered the peak by > 20% vs no FT (seeds flagged out of 3):")
    print(by[by.ft_learned > 0].round(3).to_string())
    print("\nAttack 35:\n", by.xs(35, level="attack").round(3).to_string())

    pt = poison_table(out)
    if len(pt):
        pt.to_csv(out / "poison_test.csv", index=False)
        cols = ["detected", "delay_s", "extra_alarm_s", "own_hold_pre", "own_hold_post",
                "own_post_over_pre", "alarm_frac_hold_post", "c4_update_used"]
        print("\nPoisoning test (mean over channels and seeds):")
        print(pt.groupby(["model", "mode"])[cols].mean().round(3).to_string())
        print(pt.groupby(["model", "channel", "mode"])[cols].mean().round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", required=True, choices=["poison", "report"])
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--channels", nargs="+", default=None,
                   help="poison: only these targets ('clean' = no ramp); default all")
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    {"poison": stage_poison, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
