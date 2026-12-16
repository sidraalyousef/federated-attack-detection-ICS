"""Split preprocessed HAI 23.05 data into 4 federated clients, without using labels.

HAI's normal data is 4 separate recordings (``train_segments`` 1-4), so each
recording is one client, H1-H4, with its own training part and its own
validation tail (both from ``prepare_hai``). Test data:

* H1 gets all of test1 (15 h);
* H2, H3 and H4 get test2 cut into 3 equal consecutive pieces by row count
  (``np.array_split``), in time order.

The cuts never read ``attack_labels`` or attack times. Every client's train, val
and attack data is one unbroken stretch of seconds, so ``client_windows`` and the
other SWaT helpers (``make_windows``) are safe on each client.

    d = add_differences_hai(prepare_hai("data/raw/hai"), only=...)
    clients = split_hai_clients(d)
    scores, labels, groups = points_from_clients(window_scores, clients)
    metrics(scores, labels, groups, HAI_SPLITS["test2"])
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .hai import segment_bounds

N_TEST2_PARTS = 3
HAI_SPLITS = {"test1": ["H1"], "test2": ["H2", "H3", "H4"], "combined": ["H1", "H2", "H3", "H4"]}


def split_hai_clients(d: Mapping) -> list[dict]:
    """Clients H1-H4 from the output of ``prepare_hai`` (with or without difference
    channels). Same keys as ``split_clients``, plus ``test_name`` and ``train_segment``."""
    if list(d["test_names"]) != ["test1", "test2"]:
        raise ValueError(f"expected test files ['test1', 'test2'], got {list(d['test_names'])}")
    train_b = segment_bounds(d["train_segments"])
    val_b = segment_bounds(d["val_segments"])
    ids = [int(d["train_segments"][s]) for s, _ in train_b]
    if ids != [1, 2, 3, 4] or [int(d["val_segments"][s]) for s, _ in val_b] != ids:
        raise ValueError(f"expected training segments [1, 2, 3, 4], got {ids}")
    test_b = segment_bounds(d["attack_segments"])
    if [int(d["attack_segments"][s]) for s, _ in test_b] != [1, 2]:
        raise ValueError("expected attack_segments 1 (test1) then 2 (test2)")
    (t1s, t1e), (t2s, t2e) = test_b
    parts = np.array_split(np.arange(t2s, t2e), N_TEST2_PARTS)  # row counts only
    attack_rows = [(t1s, t1e)] + [(int(p[0]), int(p[-1]) + 1) for p in parts]
    test_names = ["test1"] + ["test2"] * N_TEST2_PARTS

    clients = []
    for k, ((ts, te), (vs, ve), (s, e), test) in enumerate(
            zip(train_b, val_b, attack_rows, test_names), start=1):
        clients.append({
            "name": f"H{k}",
            "train": d["train"][ts:te],
            "val": d["val"][vs:ve],
            "attack": d["attack"][s:e],
            "attack_labels": d["attack_labels"][s:e],
            "train_timestamps": d["train_timestamps"][ts:te],
            "val_timestamps": d["val_timestamps"][vs:ve],
            "attack_timestamps": d["attack_timestamps"][s:e],
            "attack_rows": (s, e),
            "test_name": test,
            "train_segment": k,
        })
    return clients
