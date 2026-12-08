"""Name-free channel rules and transient bars for the ConvAE winners: tables and decisions.

Stages (run from the repo root):

    python -m experiments.conv_ae_generic --stage profile   # A2 + A3 tables (no training)
    python -m experiments.conv_ae_generic --stage report    # B5 diagnostics, B4 check, A3/B6 decisions

Scoring itself is done by ``experiments.conv_ae_winners`` with ``--out
experiments/conv_ae_winners/outputs/generic`` (``--transient``, ``--diff-rule``).
All outputs go to ``experiments/conv_ae_winners/outputs/generic/`` (gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loaders.channel_kinds import DIFF_SETS, channel_kind, diff_channels
from src.data_loaders.channel_profile import diff_rule_channels, frame, profile_table

OUT = Path("experiments/conv_ae_winners/outputs/generic")


def stage_profile(d0: dict, out: Path) -> None:
    train = frame(d0, "train")
    prof = profile_table(train)
    prof.insert(1, "old_kind", [channel_kind(c) for c in prof.channel])
    expected = {"actuator": "discrete", "continuous": "continuous", "analyser": "continuous"}
    prof["expected_kind"] = prof.old_kind.map(expected).fillna("?")
    prof["mismatch"] = prof.kind != prof.expected_kind
    prof.to_csv(out / "channel_profile.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nA2. Inferred kinds vs old name-based kinds (train data, scaled)")
    print(prof.round(4).to_string(index=False))
    mm = prof[prof.mismatch]
    print(f"\nMismatches ({len(mm)}):")
    print(mm[["channel", "old_kind", "kind", "n_distinct", "std"]].to_string(index=False)
          if len(mm) else "  none")

    s2 = diff_channels(d0["features"], DIFF_SETS["S2"])
    sets = {"S2": s2, "D1": diff_rule_channels(train, "D1"), "D2": diff_rule_channels(train, "D2")}
    rows = []
    for c in d0["features"]:
        rows.append({"channel": c, **{k: c in v for k, v in sets.items()}})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "diff_sets.csv", index=False)
    print("\nA3. Difference-channel sets")
    for k, v in sets.items():
        print(f"  {k} ({len(v)}): {' '.join(v)}")
    for k in ("D1", "D2"):
        extra = [c for c in sets[k] if c not in s2]
        missing = [c for c in s2 if c not in sets[k]]
        same = not extra and not missing
        print(f"  {k} vs S2: {'IDENTICAL' if same else 'differs'}; extra {extra}, missing {missing}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", choices=["profile", "report"], required=True)
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from src.data_loaders.preprocessing import prepare_swat
    print("Loading and preprocessing SWaT ...", flush=True)
    d0 = prepare_swat(args.raw_dir)
    if args.stage == "profile":
        stage_profile(d0, args.out)
    else:
        from experiments.conv_ae_generic_report import stage_report
        stage_report(d0, args)


if __name__ == "__main__":
    main()
