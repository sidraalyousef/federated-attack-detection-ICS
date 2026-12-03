"""Kind of each SWaT feature, from its tag prefix (e.g. ``FIT101`` -> ``FIT``).

Used to decide which features get an extra first-difference channel
(``experiments/conv_ae_diff_continuous``). The rule is domain knowledge, fixed
before any result was seen:

* continuous process variables get a difference: levels (LIT), flows (FIT),
  pressures (PIT) and differential pressures (DPIT);
* actuators (MV valves, P pumps, UV units) are on/off states: their difference
  is only a switch event, already visible in the raw channel;
* analysers (AIT) drift (see ``PREPROCESSING.md``): differencing amplifies their noise.

A feature whose prefix is in neither list is ``"other"`` and gets no difference.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

CONTINUOUS = ("LIT", "FIT", "PIT", "DPIT")
ACTUATOR = ("MV", "P", "UV")
ANALYSER = ("AIT",)
DIFF_SETS = {"S1": ("LIT", "FIT", "PIT", "DPIT"),   # all continuous process variables
             "S2": ("LIT", "FIT")}                  # levels and flows (mass balance)


def tag_prefix(name: str) -> str:
    """Letters before the number: ``"DPIT301"`` -> ``"DPIT"``, ``"P101"`` -> ``"P"``."""
    m = re.fullmatch(r"([A-Za-z]+)\d+", str(name).strip())
    return m.group(1).upper() if m else ""


def channel_kind(name: str) -> str:
    """``"continuous"``, ``"actuator"``, ``"analyser"`` or ``"other"``."""
    p = tag_prefix(name)
    if p in CONTINUOUS:
        return "continuous"
    if p in ACTUATOR:
        return "actuator"
    if p in ANALYSER:
        return "analyser"
    return "other"


def diff_channels(features: Iterable[str], prefixes: Iterable[str]) -> list[str]:
    """Features (in their order) whose prefix is in ``prefixes`` and that are continuous.
    Actuators, analysers and unclassified features never get a difference."""
    prefixes = {p.upper() for p in prefixes}
    return [f for f in features
            if channel_kind(f) == "continuous" and tag_prefix(f) in prefixes]
