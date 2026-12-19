"""Automatic, name-free S2 ("Option B"): find tank-style mass balances in normal data.

Physical idea behind S2: tank levels and the flows in and out of them carry the mass balance,
change in level ~ inflow - outflow. This rule looks for exactly that, with no tag names.

RULE, written down on 19 Dec 2026 before computing it on any dataset (normal data only):

1. Candidates: raw channels with more than 5 distinct values in training (the D1 set).
2. For every candidate y ("is it a level?"): target = y(t) - y(t - 60 s). Regressors: the mean
   of every OTHER candidate over the same 60 s, (t - 60, t]. Rows every 10 s.
3. Greedy forward selection (with intercept), up to 3 regressors, each step adding the one that
   raises training R^2 most, and stopping early when it raises training R^2 by less than 0.02
   (so a useless regressor is never added). Score = R^2 on the validation part with the
   training coefficients. (The early stop was added after a synthetic test, before any real
   data was used: without it the third regressor was always filled with noise.)
4. y is a "balance channel" if its validation R^2 >= 0.6 (the threshold the Physics-Attested
   paper uses for its invariants).
5. Selected = the balance channels plus the regressors chosen for them (the flows they depend
   on). These get a lag-10 difference channel; all raw channels stay inputs.

Expected on SWaT: the tank levels with their inflow and outflow meters. The RO flows with no
tank (FIT501-504) are NOT expected, so this is a mass-balance set, not a copy of S2.

Honest caveat: written after seeing S2's channels and WADI results.

    python experiments/diff_rule_balance.py data/processed/swat_scaled.npz data/processed/wadi_scaled.npz
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

LAG, STEP, MAX_REG, R2_MIN, MIN_DISTINCT, MIN_GAIN = 60, 10, 3, 0.6, 5, 0.02


def design(x: np.ndarray, cand: list[int]):
    """Targets (60 s change of each candidate) and regressors (60 s means), every STEP rows."""
    x = x[:, cand].astype(np.float64)
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    t = np.arange(LAG, len(x), STEP)
    dy = x[t] - x[t - LAG]
    mean = (cs[t + 1] - cs[t + 1 - LAG]) / LAG
    return dy, mean


def r2(y, yhat):
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - yhat) ** 2).sum() / ss if ss > 0 else 0.0


def fit(X, y, cols):
    A = np.column_stack([X[:, cols], np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def predict(X, cols, coef):
    return np.column_stack([X[:, cols], np.ones(len(X))]) @ coef


def balance_rule(train, val, features):
    feats = [str(f) for f in features]
    cand = [i for i, f in enumerate(feats) if not f.startswith("d10_")
            and len(np.unique(train[:, i])) > MIN_DISTINCT]
    names = [feats[i] for i in cand]
    dy_t, X_t = design(train, cand)
    dy_v, X_v = design(val, cand)
    found = {}
    for j, name in enumerate(names):
        chosen, prev = [], 0.0
        for _ in range(MAX_REG):
            best, best_r2 = None, -np.inf
            for k in range(len(names)):
                if k == j or k in chosen:
                    continue
                cols = chosen + [k]
                score = r2(dy_t[:, j], predict(X_t, cols, fit(X_t, dy_t[:, j], cols)))
                if score > best_r2:
                    best, best_r2 = k, score
            if chosen and best_r2 - prev < MIN_GAIN:
                break
            chosen.append(best)
            prev = best_r2
        coef = fit(X_t, dy_t[:, j], chosen)
        found[name] = {"val_r2": float(r2(dy_v[:, j], predict(X_v, chosen, coef))),
                       "train_r2": float(prev), "regressors": [names[k] for k in chosen]}
    balance = [n for n, v in found.items() if v["val_r2"] >= R2_MIN]
    selected = sorted(set(balance) | {r for n in balance for r in found[n]["regressors"]},
                      key=names.index)
    return selected, balance, found


def main():
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        selected, balance, found = balance_rule(z["train"], z["val"], z["features"])
        print(f"\n{path}: {len(found)} candidates; {len(balance)} balance channels; {len(selected)} selected")
        for n, v in sorted(found.items(), key=lambda kv: -kv[1]["val_r2"])[:12]:
            mark = "*" if n in balance else " "
            print(f"  {mark} {n:16s} val R2 {v['val_r2']:.2f} (train {v['train_r2']:.2f})  <- {', '.join(v['regressors'])}")
        print("  selected:", ", ".join(selected))
        if "swat" in path.lower():
            s2 = [f for f in found if re.match(r"^(LIT|FIT)\d+$", f)]
            print(f"  vs S2: in B not S2 {[f for f in selected if f not in s2]}; in S2 not B {[f for f in s2 if f not in selected]}")
        out = Path(path).with_name(Path(path).stem + "_diff_rule_B.json")
        out.write_text(json.dumps({"selected": selected, "balance": balance, "fits": found}, indent=1))
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
