"""Does the constant-channel rule hurt (or help) on SWaT? Final model (diffc S2 + SWA) with and without it.

The rule (``src.eval.constant_rule``, used on WADI): alarm whenever a channel whose value never
changed in the normal data (train AND validation) takes another value. It watches EVERY raw
SWaT channel that is constant in normal data, whether or not the model uses it, including
P201/P403, which ``prepare_swat`` excludes because they change outside attacks. Fit on the raw
(unscaled) normal data with the same warm-up and split as ``prepare_swat``; no labels.

The model is the frozen SWaT recipe (``CONV_AE.md`` / Part 8.6): diffc S2 + SWA, psb at bar
strength 0.25, no median floor, online fine-tuning, one stream through C1-C5. The model-only
rows should reproduce Part 8.6 (whole file F1 ~0.816).

Two versions of the rule are scored: ``rule`` watches every constant channel; ``rule_ex``
leaves out ``EXCLUDE`` (P201, P403), the channels ``prepare_swat`` already excludes because they
change outside attacks in the attack file (an earlier, post-hoc choice: say so when reporting).

Reported per seed for the whole file (C1-C5), C2-C5 and C1: model, rule, model+rule, rule_ex,
model+rule_ex. Also,
per watched channel, how many NORMAL seconds (and alarm events) the rule fires on.

    python -m experiments.swat_constant_rule --seeds 0 1 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.conv_ae_winners import data_for, metrics
from src.data_loaders.clients import points_from_clients, split_clients
from src.data_loaders.preprocessing import (ATTACK_FILE, EVAL_STRIDE, EXCLUDE, NORMAL_FILE, TRAIN_STRIDE, WINDOW,
                                            load_swat, make_windows, prepare_swat, split_normal)
from src.eval.adaptive import ratio_to_threshold
from src.eval.constant_rule import as_scores, combine, constant_rule_alarms, fit_constant_rule
from src.models import ConvAE, sensor_errors
from src.models.online import stream_scores

OUT = Path("experiments/swat_constant_rule")
WEIGHTS = "experiments/conv_ae_winners/outputs/final/weights/diffc_seed{seed}.pt"
HELD = ["C2", "C3", "C4", "C5"]


def rule_on_swat(raw_dir: Path):
    normal = load_swat(raw_dir / NORMAL_FILE)
    attack = load_swat(raw_dir / ATTACK_FILE)
    train, val = split_normal(normal)          # same warm-up and split as prepare_swat
    sensors = [c for c in normal.columns if c not in ("Timestamp", "label")]
    rule = fit_constant_rule(train[sensors].to_numpy(float), val[sensors].to_numpy(float), sensors)
    fired, which = constant_rule_alarms(attack[rule["names"]].to_numpy(float), rule)
    return rule, fired, which


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--path", default="data/raw/swat")
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    rule, fired, which = rule_on_swat(Path(a.path))
    d = data_for("diffc", prepare_swat(a.path), rule="S2")
    clients = split_clients(d, n_clients=5)
    y_all = np.asarray(d["attack_labels"]).astype(int)
    if len(fired) != len(y_all):
        raise SystemExit(f"rule rows {len(fired)} != attack rows {len(y_all)}")
    normal = y_all == 0
    print(f"rule watches {len(rule['names'])} channels: {', '.join(rule['names'])}", flush=True)
    print(f"rule fires on {int(fired.sum())} s ({int((fired & normal).sum())} of them normal, "
          f"{int((fired & ~normal).sum())} inside attacks)", flush=True)
    per = []
    for k, n in enumerate(rule["names"]):
        m = which == k
        starts = int(np.sum(np.diff(np.r_[0, (m & normal).astype(int)]) == 1))
        per.append({"channel": n, "normal_value": rule["values"][k], "fires_normal_s": int((m & normal).sum()),
                    "normal_events": starts, "fires_attack_s": int((m & ~normal).sum())})
    per = pd.DataFrame(per).sort_values("fires_normal_s", ascending=False)
    per.to_csv(a.out / "rule_channels.csv", index=False)
    print(per[per.fires_normal_s + per.fires_attack_s > 0].to_string(index=False), flush=True)

    # rule fired per client, aligned with points_from_clients (client order, all rows)
    keep = [k for k, n in enumerate(rule["names"]) if n not in EXCLUDE]
    raw_attack = load_swat(Path(a.path) / ATTACK_FILE)
    rule_ex = {"names": [rule["names"][k] for k in keep], "values": rule["values"][keep], "atol": rule["atol"]}
    fired_ex, _ = constant_rule_alarms(raw_attack[rule_ex["names"]].to_numpy(float), rule_ex)
    print(f"rule_ex (without {list(EXCLUDE)}) fires on {int(fired_ex.sum())} s "
          f"({int((fired_ex & normal).sum())} normal)", flush=True)
    fired_c = np.concatenate([fired[s:e] for s, e in (c["attack_rows"] for c in clients)])
    fired_exc = np.concatenate([fired_ex[s:e] for s, e in (c["attack_rows"] for c in clients)])
    names = [c["name"] for c in clients]
    rows = []
    for seed in a.seeds:
        path = a.out / f"runs_seed{seed}.csv"
        if path.exists():
            rows += pd.read_csv(path).to_dict("records")
            continue
        net = ConvAE(n_features=d["train"].shape[1], window=WINDOW)
        net.load_state_dict(torch.load(a.weights.format(seed=seed), map_location="cpu"))
        val_err = np.full((len(d["val"]), d["train"].shape[1]), np.nan)
        val_err[WINDOW - 1:] = sensor_errors(net, make_windows(d["val"], WINDOW, EVAL_STRIDE), device="cpu")
        o = stream_scores(net, [c["attack"] for c in clients], val_err, seed=seed, device="cpu", verbose=False,
                          train_windows=make_windows(d["train"], WINDOW, TRAIN_STRIDE))
        s, y, g = points_from_clients([ratio_to_threshold(sc, th) for sc, th in zip(o["scores"], o["thresholds"])],
                                      clients)
        out = []
        for split, cl in (("all C1-C5", names), ("C2-C5", HELD), ("C1", ["C1"])):
            for scorer, sc in (("model", s), ("rule", as_scores(fired_c)), ("model+rule", combine(s, fired_c)),
                               ("rule_ex", as_scores(fired_exc)), ("model+rule_ex", combine(s, fired_exc))):
                out.append({"seed": seed, "split": split, "scorer": scorer, **metrics(sc, y, g, cl)})
        pd.DataFrame(out).to_csv(path, index=False)
        rows += out
        for r in out:
            if r["split"] == "all C1-C5":
                print(f"  seed {seed} {r['scorer']:13s}: F1 {r['raw_f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} "
                      f"FPR {r['fpr']:.2%} attacks {r['attacks']}/{r['n_attacks']} "
                      f"false ev/day {r['false_events_per_day']:.1f}", flush=True)
    df = pd.DataFrame(rows)
    cols = ["raw_f1", "precision", "recall", "fpr", "attacks", "false_events_per_day"]
    summ = df.groupby(["split", "scorer"])[cols].mean()
    summ.to_csv(a.out / "summary.csv")
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print("\nmean over seeds:")
        print(summ.to_string())


if __name__ == "__main__":
    main()
