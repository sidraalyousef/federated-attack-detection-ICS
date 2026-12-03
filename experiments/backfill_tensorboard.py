"""TensorBoard curves for an old (pre-tracking) output folder.

    python -m experiments.backfill_tensorboard experiments/lstm_ae_centralized/outputs/drop_drifting

Reads ``<folder>/history.csv`` (columns ``epoch``, ``train_loss`` and,
optionally, ``val_loss`` / ``seconds``) and writes ``train/loss``,
``val/loss`` and ``train/seconds`` under ``<folder>/tb/``, so old runs can be
overlaid on new ones in TensorBoard. Nothing else in the folder is changed and
no registry file is written (the commit the run was made from is unknown).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLUMNS = {"train_loss": "train/loss", "val_loss": "val/loss", "seconds": "train/seconds"}


def backfill(folder: str | Path) -> Path:
    """Write the curves of ``folder/history.csv`` to ``folder/tb``; returns that path."""
    folder = Path(folder)
    hist = folder / "history.csv"
    if not hist.is_file():
        raise FileNotFoundError(f"{hist} not found")
    df = pd.read_csv(hist)
    if "epoch" not in df.columns:
        raise ValueError(f"{hist} has no 'epoch' column")
    tb = folder / "tb"
    if tb.exists() and any(tb.iterdir()):
        raise FileExistsError(f"{tb} already has event files; delete it to rewrite")
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(log_dir=str(tb)) as w:
        for _, row in df.iterrows():
            for col, tag in COLUMNS.items():
                if col in df.columns and pd.notna(row[col]):
                    w.add_scalar(tag, float(row[col]), int(row["epoch"]))
    return tb


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", type=Path, help="old output folder with history.csv")
    args = p.parse_args()
    print(f"wrote {backfill(args.folder)}")


if __name__ == "__main__":
    main()
