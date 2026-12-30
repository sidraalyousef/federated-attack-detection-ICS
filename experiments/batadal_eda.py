"""Exploratory analysis of BATADAL: prints the numbers and saves figures.

Descriptive only. It looks at the attack file, so nothing here should be used to
pick model settings or channels.

    python experiments/batadal_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loaders.batadal import (ATTACK_FILE, ATTACKS, NORMAL_FILE, RAW_DIR,  # noqa: E402
                                      attack_ids, load_batadal)

OUT = Path(__file__).with_suffix("")
TANKS = [f"L_T{i}" for i in range(1, 8)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    a = load_batadal(Path(RAW_DIR) / NORMAL_FILE).set_index("timestamp").drop(columns="att_flag")
    b = load_batadal(Path(RAW_DIR) / ATTACK_FILE).set_index("timestamp").drop(columns="att_flag")
    ids = attack_ids(b.index)
    clean = b[ids == 0]
    feats = list(a.columns)

    groups = {"tank level (L_)": "L_", "flow (F_)": "F_", "on/off status (S_)": "S_", "pressure (P_)": "P_"}
    print("channels:", {k: sum(c.startswith(v) for c in feats) for k, v in groups.items()})
    print("constant all year:", {c: float(a[c].iloc[0]) for c in feats if a[c].nunique() == 1})
    print("\ntank levels, normal year (m):")
    print(a[TANKS].describe().loc[["min", "mean", "max", "std"]].round(2).to_string())
    duty = a[[c for c in feats if c.startswith("S_")]].mean()
    print("\nshare of hours each pump/valve is on:", duty.round(2).to_dict())

    print("\nautocorrelation (normal year) at 1 h / 24 h / 168 h:")
    for c in TANKS + ["F_PU1", "P_J269"]:
        print(f"  {c}: " + " / ".join(f"{a[c].autocorr(h):.2f}" for h in (1, 24, 168)))
    corr = a.loc[:, a.nunique() > 1].corr().abs()
    pairs = [(x, y) for i, x in enumerate(corr) for y in corr.columns[i + 1:] if corr.loc[x, y] > 0.99]
    print(f"\nchannel pairs with |r| > 0.99: {len(pairs)}, e.g. {pairs[:5]}")

    print("\nmonthly mean of all scaled channels, normal year (drift check):")
    span = (a.max() - a.min()).replace(0, 1)
    z = (a - a.min()) / span
    print("  ", z.mean(axis=1).resample("MS").mean().round(3).tolist())
    shift = ((clean.mean() - a.mean()) / a.std().replace(0, np.nan)).abs().sort_values(ascending=False)
    print("normal hours of 2016 file vs 2014 year, largest mean shifts (in std):", shift.head(6).round(2).to_dict())
    print(f"values outside the 2014 range: clean 2016 hours {((clean < a.min()) | (clean > a.max())).to_numpy().mean():.2%}, "
          f"attack hours {((b[ids > 0] < a.min()) | (b[ids > 0] > a.max())).to_numpy().mean():.2%}")

    print("\nper attack: hours, channels leaving the normal range (share of attack hours outside)")
    for i, start, end in ATTACKS:
        w = b[ids == i]
        out = ((w < a.min() - 0.01 * span) | (w > a.max() + 0.01 * span)).mean()
        # mean change in units of normal std, against the same channel's normal year
        dev = ((w.mean() - a.mean()) / a.std().replace(0, np.nan)).abs().sort_values(ascending=False)
        print(f"  {i}: {len(w):>3} h | outside: {out[out > 0].sort_values(ascending=False).head(4).round(2).to_dict()}"
              f" | largest mean change: {dev.head(3).round(1).to_dict()}")

    fig, axes = plt.subplots(len(TANKS), 1, figsize=(14, 12), sharex=True)
    for ax, c in zip(axes, TANKS):
        ax.plot(b.index, b[c], lw=0.6)
        ax.axhline(a[c].min(), color="grey", lw=0.6, ls="--")
        ax.axhline(a[c].max(), color="grey", lw=0.6, ls="--")
        ax.set_ylabel(c)
        for _, s, e in ATTACKS:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="red", alpha=0.2)
    for i, s, _ in ATTACKS:
        axes[0].text(pd.Timestamp(s), a["L_T1"].max() * 1.08, str(i))
    fig.suptitle("Attack file: tank levels (red = attack, dashed = normal-year min/max)")
    fig.tight_layout()
    fig.savefig(OUT / "tank_levels_attacks.png", dpi=120)

    cols = ["L_T1", "L_T7", "F_PU1", "P_J269"]
    fig, axes = plt.subplots(1, len(cols), figsize=(16, 3.5))
    for ax, c in zip(axes, cols):
        g = a[c].groupby(a.index.hour)
        ax.plot(g.median())
        ax.fill_between(range(24), g.quantile(0.1), g.quantile(0.9), alpha=0.3)
        ax.set_title(c)
        ax.set_xlabel("hour of day")
    fig.suptitle("Normal year: daily pattern (median and 10th-90th percentile)")
    fig.tight_layout()
    fig.savefig(OUT / "daily_pattern.png", dpi=120)

    moving = a.loc[:, a.nunique() > 1]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(moving.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(moving.shape[1]), moving.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(moving.shape[1]), moving.columns, fontsize=7)
    fig.colorbar(im)
    ax.set_title("Normal year: correlation between channels")
    fig.tight_layout()
    fig.savefig(OUT / "correlation.png", dpi=120)
    print(f"\nfigures saved in {OUT}")


if __name__ == "__main__":
    main()
