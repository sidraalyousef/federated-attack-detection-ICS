"""Automatic, name-free S2, version B2: tank mass balances (Option B) + actuator-to-flow relations.

Both invariant families of the Physics-Attested FL paper (Nijsse et al. 2026, see
``literature-review-addendum-rules-physics.md``): (a) a flow meter reads its nominal value
when its pump or valve is on and ~0 when it is off; (b) change in tank level = inflow - outflow.
Option B (``diff_rule_balance.py``) covers (b). B2 adds (a).

RULE, written down on 19 Dec 2026 before computing it on any dataset (normal data only):

1. Option B exactly as in ``diff_rule_balance.py`` (balance channels and their regressors).
2. Actuator-to-flow: candidates y = raw channels with more than 5 distinct training values (D1);
   actuators = raw channels with 2-5 distinct training values. Rows every 10 s. For each y,
   greedy forward selection of up to 2 actuators; an actuator enters as one 0/1 column per
   state except the first (its states are its distinct training values); least squares with
   intercept on training rows; stop early when training R^2 rises by less than 0.02.
   y is "actuator-linked" if its validation R^2 (training coefficients) is >= 0.6.
3. Selected = Option B's selection + the actuator-linked channels. They get a lag-10
   difference channel; all raw channels stay inputs.

Expected risk, stated before running: pressures right after a pump may also follow it and be
selected, although S2 leaves them out. That would be an honest result of the rule.

Honest caveat: written after seeing S2's channels, Option B's result and WADI results.

    python experiments/diff_rule_b2.py data/processed/swat_scaled.npz data/processed/wadi_scaled.npz
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from diff_rule_balance import MIN_DISTINCT, MIN_GAIN, R2_MIN, STEP, balance_rule, r2

MAX_ACT = 2


def onehot(col: np.ndarray, states: np.ndarray) -> np.ndarray:
    return np.column_stack([(col == s).astype(np.float64) for s in states[1:]]) if len(states) > 1 \
        else np.zeros((len(col), 0))


def actuator_rule(train, val, features):
    feats = [str(f) for f in features]
    raw = [i for i, f in enumerate(feats) if not f.startswith("d10_")]
    nun = {i: len(np.unique(train[:, i])) for i in raw}
    cont = [i for i in raw if nun[i] > MIN_DISTINCT]
    acts = [i for i in raw if 2 <= nun[i] <= MIN_DISTINCT]
    tr, va = train[::STEP], val[::STEP]
    states = {a: np.unique(train[:, a]) for a in acts}
    Xt = {a: onehot(tr[:, a], states[a]) for a in acts}
    Xv = {a: onehot(va[:, a], states[a]) for a in acts}

    def design(X, chosen, n):
        return np.column_stack([X[a] for a in chosen] + [np.ones(n)])

    found = {}
    for y in cont:
        yt, yv = tr[:, y].astype(np.float64), va[:, y].astype(np.float64)
        chosen, prev = [], 0.0
        for _ in range(MAX_ACT):
            best, best_r2 = None, -np.inf
            for a in acts:
                if a in chosen:
                    continue
                A = design(Xt, chosen + [a], len(yt))
                coef, *_ = np.linalg.lstsq(A, yt, rcond=None)
                s = r2(yt, A @ coef)
                if s > best_r2:
                    best, best_r2 = a, s
            if best is None or (chosen and best_r2 - prev < MIN_GAIN):
                break
            chosen.append(best)
            prev = best_r2
        coef, *_ = np.linalg.lstsq(design(Xt, chosen, len(yt)), yt, rcond=None)
        vr2 = float(r2(yv, design(Xv, chosen, len(yv)) @ coef))
        found[feats[y]] = {"val_r2": vr2, "train_r2": float(prev), "actuators": [feats[a] for a in chosen]}
    linked = [n for n, v in found.items() if v["val_r2"] >= R2_MIN]
    return linked, found


def main():
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        feats = [str(f) for f in z["features"]]
        sel_b, balance, _ = balance_rule(z["train"], z["val"], feats)
        linked, found = actuator_rule(z["train"], z["val"], feats)
        selected = [f for f in feats if f in set(sel_b) | set(linked)]
        print(f"\n{path}")
        print(f"  Option B (mass balance): {len(sel_b)} channels: {', '.join(sel_b) or '-'}")
        print(f"  actuator-linked: {len(linked)} of {len(found)} continuous channels")
        for n, v in sorted(found.items(), key=lambda kv: -kv[1]["val_r2"])[:16]:
            mark = "*" if n in linked else " "
            print(f"   {mark} {n:16s} val R2 {v['val_r2']:.2f} (train {v['train_r2']:.2f})  <- {', '.join(v['actuators'])}")
        print(f"  B2 selected ({len(selected)}): {', '.join(selected)}")
        if "swat" in path.lower():
            s2 = [f for f in found if re.match(r"^(LIT|FIT)\d+$", f)]
            print(f"  vs S2 ({len(s2)}): in B2 not S2 {[f for f in selected if f not in s2]}; "
                  f"in S2 not B2 {[f for f in s2 if f not in selected]}")
        out = Path(path).with_name(Path(path).stem + "_diff_rule_B2.json")
        out.write_text(json.dumps({"selected": selected, "option_b": sel_b, "actuator_linked": linked,
                                   "actuator_fits": found}, indent=1))
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
