"""One table of every registered run (``experiments/registry/*.json``).

    python -m experiments.summarize
    python -m experiments.summarize --registry experiments/registry --out experiments/summary.csv

Prints the table and saves it to ``experiments/summary.csv`` (gitignored; it
is rebuilt from the registry at any time). Metrics are the pooled test
metrics of the model (all clients as one test set); a run without them (e.g. a
FedAvg run, which has no test evaluation yet) has blank cells.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.tracking import REGISTRY_DIR

SUMMARY_CSV = Path("experiments/summary.csv")

# column -> key in results["pooled"]
METRICS = {
    "raw_f1": "raw_f1",
    "pa_f1": "pa_f1",
    "pak_auc_f1": "pak_auc_f1",
    "etapr_f1": "etapr_f1",
    "auroc": "auroc",
    "fpr": "fpr",
}
COLUMNS = ["run_id", "experiment", "name", "split", "clients", "seed", "commit",
           "uncommitted", *METRICS, "attacks_detected"]


def _row(rec: dict) -> dict:
    cfg = rec.get("config") or {}
    res = rec.get("results") or {}
    pooled = res.get("pooled") or {}
    git = rec.get("git") or {}
    commit = git.get("commit")
    row = {
        "run_id": rec.get("run_id"),
        "experiment": rec.get("experiment"),
        "name": rec.get("name"),
        "split": cfg.get("split"),
        "clients": cfg.get("n_clients"),
        "seed": rec.get("seed", cfg.get("seed")),
        "commit": commit[:7] if commit else None,
        "uncommitted": git.get("uncommitted_changes"),
    }
    for col, key in METRICS.items():
        row[col] = pooled.get(key)
    det, total = pooled.get("n_segments_detected"), pooled.get("n_segments")
    row["attacks_detected"] = f"{det}/{total}" if det is not None and total is not None else None
    return row


def summarize(registry: str | Path = REGISTRY_DIR) -> pd.DataFrame:
    """Table with one row per registry file (sorted by run id, i.e. start time)."""
    rows = []
    for path in sorted(Path(registry).glob("*.json")):
        try:
            rows.append(_row(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError) as e:
            print(f"skipping {path}: {e}")
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--registry", type=Path, default=REGISTRY_DIR)
    p.add_argument("--out", type=Path, default=SUMMARY_CSV)
    args = p.parse_args()
    table = summarize(args.registry)
    if table.empty:
        print(f"no registry files in {args.registry}")
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.max_colwidth", 40, "display.float_format", "{:.3f}".format):
        print(table.drop(columns="run_id").fillna("").to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
