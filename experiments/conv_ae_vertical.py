"""Stage split with shared embeddings (vertical FL), first version: does it stop the S2 burst?

Model: ``src.models.vertical_ae.VerticalConvAE``. Every stage keeps its sensors, encoder,
decoder, errors and threshold; only embeddings (and their gradients) are shared. Two modes,
same size and training, so they differ only in what a stage gets to know:

* ``exchange``:     the server combines the embeddings of all stages;
* ``no-exchange``:  control, every stage gets back its own embedding only.

Everything else is the diffc_psb + SWA recipe: 20 epochs, SWA over epochs 11-20, psb alarm
rule, online fine-tuning every 6 h on windows where every stage is below its own p99
threshold (one calm / not calm flag per stage). The plant alarms when any stage does.

THE QUESTION, fixed before any result: S2's false-alarm rate in hours 30-48.
Separate stage models have S2 at 42 / 99.6 / 51% in those three 6 h blocks (local-only, seed 0);
the centralized model with a threshold per stage has 5 / 2 / 1%.

* ``exchange`` low, ``no-exchange`` high -> S2 needs the other stages: go on with embeddings.
* both high                              -> sharing embeddings does not fix it.
* both low                               -> the new architecture fixes it, not the sharing.

In-process simulation, not Flower yet. Development result on SWaT; nothing is tuned here.

    python -m experiments.conv_ae_vertical --epochs 2 --no-register     # quick check
    python -m experiments.conv_ae_vertical --seed 0                     # both modes
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_stage_thresholds import (
    evaluate_stream,
    stage_ratios,
    stream_by_stage,
)
from experiments.conv_ae_winners import data_for
from src.data_loaders.clients import attack_bounds, split_clients_by_stage
from src.data_loaders.preprocessing import (
    EVAL_STRIDE,
    WINDOW,
    make_windows,
    prepare_swat,
)
from src.eval.metrics import window_scores_to_points
from src.models import score_windows, sensor_errors, train_ae
from src.models.vertical_ae import VerticalConvAE
from src.tracking import start_run

EXPERIMENT = "conv_ae_vertical"
BURST_H = (30, 48)      # hours of the attack file in which S2 alone bursts


def burst_rate(points, labels, hours=BURST_H) -> float:
    """Share of normal seconds in ``hours`` with ``points`` > 1 (its threshold)."""
    a, b = (h * 3_600 for h in hours)
    s, y = np.asarray(points)[a:b], np.asarray(labels)[a:b]
    keep = (y == 0) & ~np.isnan(s)
    return float((s[keep] > 1).mean()) if keep.any() else float("nan")


def run_mode(mode: str, d: dict, groups: dict, periods, args, run) -> dict:
    """Train, stream and score one mode; saves its weights and scores in the run folder."""
    torch.manual_seed(args.seed)
    net = VerticalConvAE(groups, window=WINDOW, embed=args.embed, exchange=mode == "exchange")
    train_w, val_w = make_windows(d["train"]), make_windows(d["val"], stride=EVAL_STRIDE)
    run.logger.info(f"== {mode}: training {args.epochs} epochs")
    hist = train_ae(net, train_w, epochs=args.epochs, weight_avg="swa", seed=args.seed,
                    device=args.device, verbose=False,
                    on_epoch=run.epoch_logger(f"{mode}/"))
    val_loss = float(score_windows(net, val_w[::10], device=args.device).mean())
    run.logger.info(f"{mode}: train {hist[-1]['train_loss']:.6f}  val {val_loss:.6f}")
    torch.save(net.state_dict(), run.dir / f"{mode}.pt")
    val_err = np.full((len(d["val"]), net.n_features), np.nan)
    val_err[WINDOW - 1:] = sensor_errors(net, val_w, device=args.device)
    out = stream_by_stage(net, d["attack"], val_err, train_w, groups, gate="stage",
                          seed=args.seed, device=args.device, verbose=True)
    runs, stages, channels, points = evaluate_stream(out, d, periods, mode, args.seed)
    n = len(d["attack"])
    stage_pts = {k: window_scores_to_points(v, n, WINDOW, EVAL_STRIDE)
                 for k, v in stage_ratios(out, 99.0)[0].items() if k != "plant"}
    for row in stages:
        row["fpr_30_48h"] = burst_rate(stage_pts[row["stage"]], d["attack_labels"])
    np.savez_compressed(run.dir / f"scores_{mode}.npz", labels=d["attack_labels"], periods=periods,
                        **{k.replace(" ", "_"): v.astype(np.float32) for k, v in points.items()},
                        **{f"stage_{k}": v.astype(np.float32) for k, v in stage_pts.items()})
    pd.DataFrame(out["updates"]).to_csv(run.dir / f"updates_{mode}.csv", index=False)
    return {"train_loss": hist[-1]["train_loss"], "val_loss": val_loss, "runs": runs,
            "stages": stages, "channels": channels}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--modes", nargs="+", default=["exchange", "no-exchange"],
                   choices=["exchange", "no-exchange"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--embed", type=int, default=8,
                   help="embedding channels per stage (x 15 time steps per 60 s window)")
    p.add_argument("--raw-dir", default="data/raw/swat")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=None, help="base folder for run folders")
    p.add_argument("--no-register", action="store_true", help="no registry file (quick checks)")
    a = p.parse_args()
    if a.epochs < 2 or a.embed < 1:
        p.error("--epochs must be at least 2 and --embed at least 1")
    if a.threads:
        torch.set_num_threads(a.threads)
        if os.environ.get("OMP_NUM_THREADS") != str(a.threads):
            print(f"WARNING: set OMP_NUM_THREADS={a.threads} for reproducible numbers", flush=True)
    print("Loading and preprocessing SWaT ...", flush=True)
    d = data_for("diffc", prepare_swat(a.raw_dir), rule="S2")
    feats = list(d["features"])
    groups = {c["name"]: [feats.index(f) for f in c["features"]] for c in split_clients_by_stage(d)}
    periods = np.empty(len(d["attack"]), dtype="<U2")
    for k, (s, e) in enumerate(attack_bounds(d["attack_timestamps"], 5), start=1):
        periods[s:e] = f"C{k}"
    name = f"Vertical embeddings diffc_psb SWA stage-{len(groups)} embed{a.embed}"
    config = {"name": name, "model": "VerticalConvAE", "split": "stage", "modes": a.modes,
              "client_names": list(groups), "client_channels": {k: len(g) for k, g in groups.items()},
              "embed": a.embed, "epochs": a.epochs, "swa": "second half of the epochs",
              "diff_rule": "S2", "finetune_gate": "every stage below its own p99",
              "alarm_rule": "psb, one threshold per stage", "runner": "in-process simulation",
              "strategy": "vertical (shared embeddings)", "seed": a.seed, "device": a.device,
              "threads": torch.get_num_threads(), "data": a.raw_dir}
    with start_run(EXPERIMENT, name, config, a.seed, base_dir=a.out,
                   register=not a.no_register) as run:
        res = {m: run_mode(m, d, groups, periods, a, run) for m in a.modes}
        runs, stages, channels = (pd.DataFrame([r for m in res.values() for r in m[k]])
                                  .rename(columns={"gate": "mode"})
                                  for k in ("runs", "stages", "channels"))
        runs = runs[runs.rule != "plant"]      # one shared threshold: not the stage-split rule
        for df, f in ((runs, "runs"), (stages, "stages"), (channels, "alarm_channels")):
            df.to_csv(run.dir / f"{f}.csv", index=False)
        pd.set_option("display.width", 200)
        show = runs[runs.split.isin(["C2-C5 (test)", "C2-C5 without longest attack"])]
        run.logger.info("Plant alarm (any stage), C2-C5\n" + show.set_index(["split", "mode", "rule"])[
            ["raw_f1", "recall", "fpr", "attacks"]].round(3).to_string())
        run.logger.info("Each stage alone, C2-C5, p99 (fpr_30_48h: hours 30-48 only)\n"
                        + stages.set_index(["mode", "stage"])[["fpr", "fpr_30_48h", "recall"]]
                        .round(3).to_string())
        run.finish({m: {"train_loss": r["train_loss"], "val_loss": r["val_loss"],
                        "runs": [x for x in r["runs"] if x["rule"] != "plant"],
                        "stages": r["stages"]} for m, r in res.items()})


if __name__ == "__main__":
    main()
