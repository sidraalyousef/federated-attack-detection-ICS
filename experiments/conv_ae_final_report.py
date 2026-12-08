"""Tables for ``experiments/conv_ae_winners/RESULTS_final.md`` (final 5-seed SWaT run).

Reads what ``experiments.conv_ae_winners`` wrote to ``--out`` (``scores/<model>_seed<k>.npz``
and the per-pass run tables ``runs_<pass>.csv``: S2 and D1 are separate passes because
``--diff-rule`` applies to the whole call) and writes, next to them:

* ``runs.csv`` / ``summary.csv``: the passes merged (mean / std over seeds);

* ``attacks.csv``: one row per attack x model x seed (caught, caught with the
  15-min grace, delay);
* ``tables.md``: the markdown tables of the report (mean ± std over seeds, worst
  seed, per-attack counts, comparison with earlier runs).

Nothing is chosen here: it only summarizes a measurement run.

    python -m experiments.conv_ae_final_report --out experiments/conv_ae_winners/outputs/final

The two scoring passes (they load the cached scores, so they only recompute metrics):

    python -m experiments.conv_ae_winners --models psb diffc --seeds 0 1 2 3 4 --out <out>
    mv <out>/runs.csv <out>/runs_S2.csv
    python -m experiments.conv_ae_winners --models diffc --diff-rule D1 --seeds 0 1 2 3 4 --out <out>
    mv <out>/runs.csv <out>/runs_D1.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.late_alarms import grace_periods
from src.eval.metrics import get_segments
from src.eval.recovery import alarms

OUT = Path("experiments/conv_ae_winners/outputs/final")
MODELS = {"psb": "psb_online", "diffc": "diffc_psb + SWA (S2)",
          "diffc_D1": "diffc_psb + SWA (D1)"}
SPLITS = ["C1 (dev)", "C2-C5 (test)", "C1-C5 (whole file)"]
# (column, header, format, scale)
COLS = [("raw_f1", "F1", ".3f", 1), ("precision", "Prec", ".3f", 1), ("recall", "Rec", ".3f", 1),
        ("fpr", "FPR %", ".2f", 100), ("pa_f1", "PA F1", ".3f", 1),
        ("pak_auc_f1", "PA%K-AUC", ".3f", 1), ("etapr_f1", "eTaPR F1", ".3f", 1),
        ("auroc", "AUROC", ".3f", 1), ("auprc", "AUPR", ".3f", 1),
        ("attacks", "attacks", ".1f", 1), ("attacks_late", "+15 min", ".1f", 1),
        ("false_events_per_day", "false ev/day", ".1f", 1),
        ("median_delay_s", "median delay s", ".0f", 1)]
# worst seed: lowest F1, highest FPR, most false events
WORST = [("raw_f1", "min"), ("fpr", "max"), ("false_events_per_day", "max")]


def pm(x: pd.Series, fmt: str, scale: float) -> str:
    x = x.astype(float) * scale
    return f"{x.mean():{fmt}} ± {x.std(ddof=1):{fmt}}"


def split_tables(runs: pd.DataFrame) -> str:
    out = []
    for split in SPLITS:
        r = runs[runs.split == split]
        n_att = int(r.n_attacks.iloc[0])
        out.append(f"### {split}: mean ± std over {r.seed.nunique()} seeds ({n_att} attacks)\n")
        out.append("| model | " + " | ".join(h for _, h, _, _ in COLS) + " |")
        out.append("|---|" + "---|" * len(COLS))
        for m, label in MODELS.items():
            rm = r[r.model == m]
            if rm.empty:
                continue
            out.append(f"| {label} | " + " | ".join(pm(rm[c], f, s) for c, _, f, s in COLS) + " |")
        out.append("\nWorst seed (seed in brackets):\n")
        out.append("| model | lowest F1 | highest FPR % | most false ev/day |")
        out.append("|---|---|---|---|")
        for m, label in MODELS.items():
            rm = r[r.model == m].set_index("seed")
            if rm.empty:
                continue
            cells = []
            for c, how in WORST:
                k = rm[c].idxmin() if how == "min" else rm[c].idxmax()
                v = rm.loc[k, c] * (100 if c == "fpr" else 1)
                cells.append(f"{v:.3f} ({k})" if c == "raw_f1" else f"{v:.2f} ({k})")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def attack_rows(out: Path, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for seed in sorted(runs[runs.model == m].seed.unique()):
            z = np.load(out / "scores" / f"{m}_seed{seed}.npz")
            s, y, g = z["scores"].astype(float), z["labels"].astype(int), z["groups"]
            a = alarms(s)
            segs = get_segments(y)
            periods = grace_periods(y)
            for k, ((st, en), (_, pe)) in enumerate(zip(segs, periods), start=1):
                hit = np.flatnonzero(a[st:en])
                rows.append({"attack": k, "client": str(g[st]), "start_s": int(st),
                             "duration_s": int(en - st), "model": m, "seed": int(seed),
                             "caught": bool(hit.size), "caught_grace": bool(a[st:pe].any()),
                             "delay_s": float(hit[0]) if hit.size else np.nan})
    return pd.DataFrame(rows)


def attack_table(att: pd.DataFrame) -> str:
    n = att.groupby("model").seed.nunique()
    piv = att.pivot_table(index=["attack", "client", "start_s", "duration_s"], columns="model",
                          values="caught", aggfunc="sum").reset_index()
    out = [f"| # | client | start (s into attack file) | length (s) | "
           + " | ".join(f"{MODELS[m]} (/{n[m]})" for m in MODELS if m in piv) + " |",
           "|---|---|---|---|" + "---|" * sum(m in piv for m in MODELS)]
    for _, r in piv.iterrows():
        out.append(f"| {r.attack} | {r.client} | {r.start_s} | {r.duration_s} | "
                   + " | ".join(str(int(r[m])) for m in MODELS if m in piv) + " |")
    tot = {m: piv[m] for m in MODELS if m in piv}
    out.append("")
    for m, v in tot.items():
        out.append(f"- {MODELS[m]}: caught by all {n[m]} seeds {int((v == n[m]).sum())}, "
                   f"by some {int(((v > 0) & (v < n[m])).sum())}, by none {int((v == 0).sum())}")
    return "\n".join(out)


def comparison(runs: pd.DataFrame, root: Path) -> str:
    """Same metrics from earlier runs, C2-C5 only."""
    test = "C2-C5 (test)"
    show = [("raw_f1", "F1", ".3f", 1), ("fpr", "FPR %", ".2f", 100),
            ("attacks", "attacks /23", ".1f", 1),
            ("false_events_per_day", "false ev/day", ".1f", 1)]
    lines = ["| model | run | seeds | " + " | ".join(h for _, h, _, _ in show) + " |",
             "|---|---|---|" + "---|" * len(show)]

    def add(df, m, run, seeds):
        r = df[(df.model == m) & (df.split == test) & df.seed.isin(seeds)]
        if r.empty:
            return
        lines.append(f"| {MODELS[m]} | {run} | {','.join(map(str, seeds))} | "
                     + " | ".join(f"{r[c].astype(float).mean() * s:{f}}" for c, _, f, s in show)
                     + " |")

    gen = root / "generic" / "runs.csv"
    sft = root / "safe_ft" / "runs.csv"
    gen = pd.read_csv(gen) if gen.exists() else None
    sft = pd.read_csv(sft) if sft.exists() else None
    for m in MODELS:
        add(runs, m, "**final (this run)**", [0, 1, 2, 3, 4])
        add(runs, m, "final, seeds 0-2 only", [0, 1, 2])
        if gen is not None:
            add(gen, m, "generic (default threads)", [0, 1, 2])
        if sft is not None:
            add(sft, m, "safe_ft plain FT (3 threads)", [0, 1, 2])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    parts = sorted(args.out.glob("runs_*.csv"))
    if not parts:
        raise SystemExit(f"no runs_*.csv in {args.out}")
    runs = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    runs = runs[runs.model.isin(list(MODELS))].drop_duplicates(["model", "seed", "split"])
    runs.to_csv(args.out / "runs.csv", index=False)
    cols = [c for c in runs.columns
            if c not in ("model", "seed", "split", "threads", "omp_num_threads")]
    runs.groupby(["split", "model"], sort=False)[cols].agg(["mean", "std"]).to_csv(
        args.out / "summary.csv")
    att = attack_rows(args.out, runs)
    att.to_csv(args.out / "attacks.csv", index=False)
    md = ["## Results by split\n", split_tables(runs),
          "## Per attack: seeds that catch it (alarm inside the attack)\n", attack_table(att),
          "\n## Comparison with earlier runs (C2-C5)\n", comparison(runs, args.out.parent)]
    text = "\n".join(md) + "\n"
    (args.out / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
