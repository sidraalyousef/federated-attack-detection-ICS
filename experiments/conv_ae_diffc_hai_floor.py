"""POST-HOC: the psb median floor on HAI's test data. Not part of the frozen HAI test.

The frozen results (``conv_ae_diffc_hai/RESULTS.md``) stay the headline. This asks whether
lowering the alarm threshold catches more attacks. FIXED BEFORE ANY RESULT HERE:

* c = 0.3, chosen on SWaT C1 (``conv_ae_diffc_floor/NOTES.md``). No other value is run.
* Four variants, all reported: floor c in {0, 0.3} x score over {all, raw} channels.
  ``raw`` leaves the difference channels out of the score only; the model still has them.
* floor = c x median over the scored channels of each channel's median validation error.
* Everything else is the frozen recipe (per-client threshold, streaming, fine-tuning).
* c = 0 / all is the frozen rule, as a check against the original runs.

Weights: from ``conv_ae_diffc_hai_top_channel`` (retrained with the frozen recipe).

    python -m experiments.conv_ae_diffc_hai_floor --model pers3 --seeds 0 1 2

``--model fedavg`` (no personalisation) was added after the central / pers3 results were seen,
to test whether personalisation causes H4's false alarms.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import src.models.online as online
from experiments.conv_ae_diffc_floor import median_floor, plant_floor
from experiments.conv_ae_diffc_hai_top_channel import OUT as WEIGHTS
from experiments.conv_ae_diffc_hai_top_channel import new_model, personalize
from experiments.conv_ae_winners import metrics
from src.data_loaders.channel_profile import diff_rule_channels, frame
from src.data_loaders.clients import points_from_clients
from src.data_loaders.differences import LAG
from src.data_loaders.hai import add_differences_hai
from src.data_loaders.hai_clients import HAI_SPLITS, split_hai_clients
from src.data_loaders.preprocessing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW, make_windows
from src.eval.adaptive import ratio_to_threshold
from src.models import sensor_errors

OUT = Path("experiments/conv_ae_diffc_hai_floor")
VARIANTS = [(0.0, "all"), (0.3, "all"), (0.0, "raw"), (0.3, "raw")]


def load(npz) -> dict:
    """The cached arrays with constant-in-train channels dropped and D1 differences."""
    z = np.load(npz)
    tr = z["train"]
    keep = [i for i in range(tr.shape[1]) if tr[:, i].min() != tr[:, i].max()]
    d = {"features": [str(z["features"][i]) for i in keep], "test_names": ["test1", "test2"],
         "attack_labels": z["labels"]}
    for k in ("train", "val", "attack"):
        d[k] = z[k][:, keep]
        d[f"{k}_segments"], d[f"{k}_timestamps"] = z[f"{k}_segments"], z[f"{k}_timestamps"]
    return add_differences_hai(d, LAG, only=diff_rule_channels(frame(d, "train"), "D1"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--npz", default="data/processed/hai_scaled.npz")
    p.add_argument("--model", choices=["central", "fedavg", "pers3"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS / "outputs")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    (a.out / "outputs").mkdir(parents=True, exist_ok=True)
    d = load(a.npz)
    clients = split_hai_clients(d)
    is_diff = np.array([f.startswith(f"d{LAG}_") for f in d["features"]])

    def errors(scope):
        def f(*args, **kw):
            e = np.array(sensor_errors(*args, **kw))
            if scope == "raw":
                e[:, is_diff] = np.nan        # ignored by medians, bars and the max
            return e
        return f

    rows = []
    for seed in a.seeds:
        g = torch.load(a.weights_dir / f"{'central' if a.model == 'central' else 'fedavg'}_seed{seed}.pt",
                       map_location="cpu")
        states = [personalize(g, d, c, seed) if a.model == "pers3" else g for c in clients]
        for c_floor, scope in VARIANTS:
            online.sensor_errors = errors(scope)
            ratios, factors = [], {}
            for c, st in zip(clients, states):
                net = new_model(d, seed)
                net.load_state_dict(st)
                val_err = np.full((len(c["val"]), len(is_diff)), np.nan)
                val_err[WINDOW - 1:] = online.sensor_errors(
                    net, make_windows(c["val"], WINDOW, EVAL_STRIDE), device="cpu")
                used = val_err[:, ~is_diff] if scope == "raw" else val_err
                with median_floor(plant_floor(used, c_floor)):
                    out = online.stream_scores(net, [c["attack"]], val_err, seed=seed, device="cpu",
                                               train_windows=make_windows(c["train"], WINDOW, TRAIN_STRIDE),
                                               verbose=False)
                ratios.append(ratio_to_threshold(out["scores"][0], out["thresholds"][0]))
                factors[c["name"]] = out["factor"]
            s, y, grp = points_from_clients(ratios, clients)
            np.savez_compressed(a.out / "outputs" / f"{a.model}_c{c_floor}_{scope}_seed{seed}.npz",
                                scores=s.astype(np.float32), labels=y, groups=grp)
            for split, names in {**HAI_SPLITS, **{c["name"]: [c["name"]] for c in clients}}.items():
                rows.append({"model": a.model, "c": c_floor, "scope": scope, "seed": seed, "split": split,
                             "factor": np.mean([factors[n] for n in names]), **metrics(s, y, grp, names)})
            r = next(r for r in rows[::-1] if r["split"] == "combined")
            print(f"{a.model} seed {seed} c {c_floor} {scope}: F1 {r['raw_f1']:.3f} FPR {r['fpr']:.2%} "
                  f"AUROC {r['auroc']:.3f} attacks {r['attacks']}/{r['n_attacks']}", flush=True)
            pd.DataFrame(rows).to_csv(a.out / f"runs_{a.model}.csv", index=False)


if __name__ == "__main__":
    main()
