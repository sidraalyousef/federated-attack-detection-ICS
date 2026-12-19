"""A label-free rule beside the model: alarm when a channel that never changed in normal data changes.

Channels that are constant in the normal data are dropped before the model sees them (they carry no
information for an autoencoder). Some of them are exactly what an attacker touches: a valve or
pump status, a setpoint. This rule watches them instead:

* fit: every channel whose value is the same in all normal rows (train AND validation), with that value;
* alarm: any second where at least one of those channels differs from its normal value.

Nothing here reads attack labels or test data to decide which channels to watch. Report it as a
separate rule next to the model, and combined with it (an alarm if either fires) via :func:`combine`.

    rule = fit_constant_rule(train_raw, val_raw, names)       # raw (unscaled) values
    fired, which = constant_rule_alarms(test_raw_for(rule), rule)
    s_both = combine(model_scores, fired)                     # for metrics(s, y, g, ...)
"""
from __future__ import annotations

import numpy as np

RULE_SCORE = 2.0   # above the alarm level 1.0 used by ``ratio_to_threshold`` / ``metrics``


def fit_constant_rule(train, val, names, atol: float = 0.0) -> dict:
    """``{"names": [...], "values": array}`` for columns constant in train and in val, with the
    same value in both. ``train`` / ``val`` are 2-D raw arrays with columns ``names``."""
    train, val = np.asarray(train, dtype=float), np.asarray(val, dtype=float)
    keep, values = [], []
    for i, n in enumerate(names):
        v = train[0, i]
        if np.all(np.abs(train[:, i] - v) <= atol) and np.all(np.abs(val[:, i] - v) <= atol):
            keep.append(n)
            values.append(v)
    return {"names": keep, "values": np.array(values, dtype=float), "atol": atol}


def constant_rule_alarms(test, rule: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(fired, which)``: per second, whether any watched channel left its normal value, and the
    index (into ``rule["names"]``) of the first channel that did (-1 when none). ``test`` holds the
    watched channels only, in ``rule["names"]`` order."""
    test = np.asarray(test, dtype=float)
    if test.shape[1] != len(rule["names"]):
        raise ValueError("test must have one column per watched channel")
    off = np.abs(test - rule["values"][None, :]) > rule["atol"]
    fired = off.any(axis=1)
    which = np.where(fired, off.argmax(axis=1), -1)
    return fired, which


def as_scores(fired) -> np.ndarray:
    """The rule as a score on the model's scale: ``RULE_SCORE`` when it fires, else 0."""
    return np.where(np.asarray(fired, dtype=bool), RULE_SCORE, 0.0)


def combine(model_scores, fired) -> np.ndarray:
    """Alarm if either fires: the larger of the model score (alarm level 1.0) and the rule score.
    A NaN model score (start of the stream) takes the rule's value."""
    return np.fmax(np.asarray(model_scores, dtype=float), as_scores(fired))
