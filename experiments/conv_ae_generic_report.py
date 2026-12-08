"""Report stage of ``experiments.conv_ae_generic``: B4/B5 diagnostics and the A3/B6 decisions.

Reads the streamed scores of ``experiments.conv_ae_winners`` (``<out>/scores/<name>_seed<k>.npz``)
and writes ``links.csv``, ``transient_share.csv``, ``false_events.csv``,
``attack_transient_check.csv``, ``runs.csv``, ``summary.csv`` and ``decisions.csv``.

"Backwash-related" (diagnostics only, the one place a tag name is read): a false
alarm event that overlaps 60 s before to 300 s after a P602 on-switch, as in the
old backwash diagnosis.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.conv_ae_winners import SPLITS, metrics
from src.eval.recovery import alarm_events, alarms, attacks, classify_events

DEV, TEST, WHOLE = "C1 (dev)", "C2-C5 (test)", "C1-C5 (whole file)"
PAIRS = [("psb", "psb_tb"), ("diffc", "diffc_tb")]            # B6: baseline vs transient bars
RULE_MODELS = ["diffc", "diffc_D2", "diffc_D1"]               # A3: S2 vs data rules
NEAR = (60, 300)
FLAG_SHARE = 0.30


def load(out, name, seed):
    p = out / "scores" / f"{name}_seed{seed}.npz"
    return np.load(p, allow_pickle=False) if p.exists() else None


def near_backwash(x_pump: np.ndarray) -> np.ndarray:
    on = x_pump > 0.5
    out = np.zeros(len(on), bool)
    for s in np.flatnonzero(on[1:] & ~on[:-1]) + 1:
        out[max(0, s - NEAR[0]):s + NEAR[1]] = True
    return out


def split_mask(g, split):
    return np.isin(g, SPLITS[split])


def false_events(s, y, g, near, split):
    m = split_mask(g, split)
    s, y, g, near = s[m], y[m], g[m], near[m]
    valid = ~np.isnan(s)
    ev = alarm_events(alarms(s) & valid, g, 60)
    cls = classify_events(ev, y, g, recovery=900)
    days = ((y == 0) & valid).sum() / 86_400
    bw = sum(c == "false" and near[a:b].any() for (a, b), c in zip(ev, cls))
    tot = sum(c == "false" for c in cls)
    return {"false_events_per_day": tot / days, "backwash_per_day": bw / days,
            "other_per_day": (tot - bw) / days}


def stage_report(d0: dict, args) -> None:
    out, seeds = args.out, args.seeds
    feats0 = list(d0["features"])
    near = near_backwash(d0["attack"][:, feats0.index("P602")])
    pd.set_option("display.width", 220)

    # ---------------------------------------------------------------- runs / summary
    names = sorted({p.stem.rsplit("_seed", 1)[0] for p in (out / "scores").glob("*_seed*.npz")})
    rows, fe_rows = [], []
    for name in names:
        for seed in seeds:
            z = load(out, name, seed)
            if z is None:
                continue
            s, y, g = z["scores"].astype(float), z["labels"], z["groups"]
            for split in SPLITS:
                rows.append({"model": name, "seed": seed, "split": split, **metrics(s, y, g, SPLITS[split])})
                fe_rows.append({"model": name, "seed": seed, "split": split,
                                **false_events(s, y, g, near, split)})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    fe = pd.DataFrame(fe_rows)
    fe.to_csv(out / "false_events.csv", index=False)
    cols = {"raw_f1": "F1", "precision": "P", "recall": "R", "fpr": "FPR", "auroc": "AUROC",
            "auprc": "AUPR", "attacks": "attacks", "false_events_per_day": "false_events_day",
            "median_delay_s": "median_delay_s"}
    summ = []
    for split in (DEV, TEST):
        r = runs[runs.split == split].groupby("model")[list(cols)].agg(["mean", "std"])
        r.columns = [f"{cols[a]}_{b}" for a, b in r.columns]
        whole = runs[runs.split == WHOLE].groupby("model")["attacks"].agg(["mean", "std"])
        r["attacks_whole35_mean"], r["attacks_whole35_std"] = whole["mean"], whole["std"]
        r["n_attacks"] = runs[runs.split == split].groupby("model")["n_attacks"].first()
        r["n_seeds"] = runs[runs.split == split].groupby("model")["seed"].nunique()
        r.insert(0, "split", split)
        summ.append(r.reset_index())
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)
    show = ["split", "model", "n_seeds", "F1_mean", "P_mean", "R_mean", "FPR_mean", "AUROC_mean",
            "AUPR_mean", "attacks_mean", "n_attacks", "attacks_whole35_mean", "false_events_day_mean",
            "median_delay_s_mean"]
    print("\nSummary (mean over seeds)")
    print(summary[show].round(4).to_string(index=False))
    print("\nFalse events/day, backwash-related vs other (mean over seeds)")
    print(fe[fe.split != WHOLE].groupby(["split", "model"])[
        ["false_events_per_day", "backwash_per_day", "other_per_day"]].mean().round(2).to_string())

    # ---------------------------------------------------------------- links / shares / attacks
    link_rows, share_rows, att_rows = [], [], []
    for base, tbn in PAIRS + [(f"{m}", f"{m}_tb") for m in ("diffc_D1", "diffc_D2")]:
        for seed in seeds:
            zb, zt = load(out, base, seed), load(out, tbn, seed)
            if zt is None:
                continue
            feats = list(zt["features"])
            links = json.loads(str(zt["links"]))
            nev = json.loads(str(zt["n_val_events"]))
            for a, ch in links.items():
                for k, l in sorted(ch.items(), key=lambda kv: -kv[1]):
                    link_rows.append({"model": tbn, "seed": seed, "actuator": a, "n_val_events": nev[a],
                                      "channel": feats[int(k)], "lift": l})
            mask, vmask, g = zt["mask"], zt["val_mask"], zt["groups"]
            valid = ~np.isnan(zt["scores"])
            for j, f in enumerate(feats):
                r = {"model": tbn, "seed": seed, "channel": f, "used": bool(zt["used"][j]),
                     "bar_steady": float(zt["bar_steady"][j]), "bar_trans": float(zt["bar_trans"][j]),
                     "val_share": float(vmask[:, j].mean())}
                for split in (DEV, TEST):
                    m = split_mask(g, split) & valid
                    r[f"share_{split.split()[0]}"] = float(mask[m, j].mean())
                r["flag_gt30"] = max(r["val_share"], r["share_C1"], r["share_C2-C5"]) > FLAG_SHARE
                share_rows.append(r)
            share_rows.append({"model": tbn, "seed": seed, "channel": "ANY",
                               "val_share": float(vmask.any(axis=1).mean()),
                               **{f"share_{sp.split()[0]}": float(mask[split_mask(g, sp) & valid].any(axis=1).mean())
                                  for sp in (DEV, TEST)}})
            if zb is None:
                continue
            y = zt["labels"]
            ab, at = alarms(zb["scores"].astype(float)), alarms(zt["scores"].astype(float))
            sb = np.nan_to_num(zb["scores"].astype(float), nan=-np.inf)
            for i, (a, b) in enumerate(attacks(y, g)):
                peak = a + int(np.argmax(sb[a:b]))
                top = int(zb["top"][peak])
                hit_b, hit_t = np.flatnonzero(ab[a:b]), np.flatnonzero(at[a:b])
                att_rows.append({
                    "model": tbn, "seed": seed, "attack": i + 1, "client": g[a], "start_row": a,
                    "length_s": b - a, "caught_base": hit_b.size > 0, "caught_tb": hit_t.size > 0,
                    "lost": hit_b.size > 0 and hit_t.size == 0,
                    "gained": hit_b.size == 0 and hit_t.size > 0,
                    "any_channel_transient_share": float(mask[a:b].any(axis=1).mean()),
                    "base_top_channel": feats[top] if top >= 0 else "",
                    "top_channel_transient_at_peak": bool(top >= 0 and mask[peak, top]),
                    "top_channel_transient_share": float(mask[a:b, top].mean()) if top >= 0 else np.nan,
                    "delay_base_s": float(hit_b[0]) if hit_b.size else np.nan,
                    "delay_tb_s": float(hit_t[0]) if hit_t.size else np.nan})
    links_df = pd.DataFrame(link_rows)
    links_df.to_csv(out / "links.csv", index=False)
    share = pd.DataFrame(share_rows)
    share.to_csv(out / "transient_share.csv", index=False)
    att = pd.DataFrame(att_rows)
    att.to_csv(out / "attack_transient_check.csv", index=False)

    if len(links_df):
        print("\nB5. Links learned on validation (seed 0)")
        for m, grp in links_df[links_df.seed == seeds[0]].groupby("model", sort=False):
            print(f"  {m}:")
            for a, ga in grp.groupby("actuator", sort=False):
                print(f"    {a} ({ga.n_val_events.iloc[0]} switches) -> " +
                      ", ".join(f"{c} {l:.2f}" for c, l in zip(ga.channel, ga.lift)))
        print("\n  Links found in every seed:")
        stable = links_df.groupby(["model", "actuator", "channel"]).seed.nunique()
        print(stable[stable == len(seeds)].reset_index()[["model", "actuator", "channel"]]
              .groupby(["model", "actuator"]).channel.apply(" ".join).to_string())
        bw = links_df[links_df.actuator.isin(["P602", "MV301", "MV303"])]
        print("\n  Backwash check (P602/MV301/MV303 -> ?):")
        print(bw.groupby(["model", "actuator"]).channel.apply(lambda c: " ".join(sorted(set(c)))).to_string()
              if len(bw) else "    no links from the backwash actuators")
    if len(share):
        print("\nB5. Share of seconds in transient mode (mean over seeds)")
        any_ = share[share.channel == "ANY"].groupby("model")[["val_share", "share_C1", "share_C2-C5"]].mean()
        print("  any channel:\n" + any_.round(3).to_string())
        used = share[(share.channel != "ANY") & (share.used == True)]  # noqa: E712
        print("  channels with their own transient bar (val share, test share, bar_trans/bar_steady):")
        agg = used.assign(ratio=used.bar_trans / used.bar_steady).groupby(["model", "channel"])[
            ["val_share", "share_C1", "share_C2-C5", "ratio"]].mean()
        print(agg.round(3).to_string())
        fl = share[share.flag_gt30 == True]  # noqa: E712
        print("  FLAG >30% transient: " + (", ".join(sorted(set(fl.model + ":" + fl.channel))) or "none"))
    if len(att):
        print("\nB4. Attacks and transient mode (per model, seed)")
        lost = att[att.lost]
        print(att.groupby("model")[["any_channel_transient_share", "top_channel_transient_at_peak",
                                     "lost", "gained"]].agg({"any_channel_transient_share": "mean",
                                                             "top_channel_transient_at_peak": "sum",
                                                             "lost": "sum", "gained": "sum"}).to_string())
        print("  attacks caught by the baseline and missed with transient bars:")
        print(lost[["model", "seed", "attack", "client", "base_top_channel",
                    "top_channel_transient_at_peak", "any_channel_transient_share"]].to_string(index=False)
              if len(lost) else "    none")

    # ---------------------------------------------------------------- decisions (C1 dev, mean of seeds)
    dev = runs[runs.split == DEV].groupby("model")[["raw_f1", "fpr", "attacks"]].mean()
    fe_dev = runs[runs.split == DEV].groupby("model")["false_events_per_day"].mean()
    dec = []
    for base, tbn in PAIRS + [("diffc_D2", "diffc_D2_tb"), ("diffc_D1", "diffc_D1_tb")]:
        if base not in dev.index or tbn not in dev.index:
            continue
        drop = 1 - fe_dev[tbn] / fe_dev[base] if fe_dev[base] > 0 else np.nan
        c1, c2, c3 = drop >= 0.15, dev.attacks[tbn] >= dev.attacks[base], dev.raw_f1[tbn] >= dev.raw_f1[base] - 0.01
        dec.append({"rule": "B6 transient bars", "model": base, "candidate": tbn,
                    "fe_day_base": fe_dev[base], "fe_day_cand": fe_dev[tbn], "fe_drop": drop,
                    "attacks_base": dev.attacks[base], "attacks_cand": dev.attacks[tbn],
                    "f1_base": dev.raw_f1[base], "f1_cand": dev.raw_f1[tbn],
                    "pass_fe": c1, "pass_attacks": c2, "pass_f1": c3, "keep": bool(c1 and c2 and c3)})
    for cand in ("diffc_D2", "diffc_D1"):
        if cand not in dev.index or "diffc" not in dev.index:
            continue
        c1 = dev.raw_f1[cand] >= dev.raw_f1["diffc"] - 0.01
        c2 = dev.fpr[cand] <= dev.fpr["diffc"] + 0.002
        c3 = dev.attacks[cand] >= dev.attacks["diffc"] - 1
        dec.append({"rule": "A3 diff rule", "model": "diffc", "candidate": cand,
                    "f1_base": dev.raw_f1["diffc"], "f1_cand": dev.raw_f1[cand],
                    "fpr_base": dev.fpr["diffc"], "fpr_cand": dev.fpr[cand],
                    "attacks_base": dev.attacks["diffc"], "attacks_cand": dev.attacks[cand],
                    "pass_f1": c1, "pass_fpr": c2, "pass_attacks": c3, "keep": bool(c1 and c2 and c3)})
    dec = pd.DataFrame(dec)
    dec.to_csv(out / "decisions.csv", index=False)
    print("\nDecisions (C1 dev, mean over seeds)")
    print(dec.round(4).to_string(index=False) if len(dec) else "  nothing to decide yet")
