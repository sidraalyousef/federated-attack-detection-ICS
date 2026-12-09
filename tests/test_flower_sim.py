"""End-to-end check of the Flower simulation on tiny synthetic data.

Skipped unless Ray is installed (``pip install "flwr[simulation]"``, Linux/macOS).
Checks that the Flower run gives the same result as the in-process FedAvg script,
and that FedProx actually changes training. Takes about a minute.
"""
import json
import sys

import numpy as np
import pytest

pytest.importorskip("ray")

import experiments.conv_ae_diffc_fedavg as inproc
import experiments.conv_ae_diffc_flower_fedprox as flower

F = 12


def _fake_load(raw_dir, rule="S2"):
    rng = np.random.default_rng(0)
    return {"features": [f"s{i}" for i in range(9)] + [f"d10_s{i}" for i in range(3)],
            "diff_scale": np.ones(3), "diff_lag": 10,
            "train": rng.random((100, F)).astype(np.float32)}


def _fake_split(d, n_clients=5):
    rng = np.random.default_rng(1)
    clients = []
    for k in range(n_clients):
        attack = rng.random((1500, F)).astype(np.float32)
        y = np.zeros(1500, int)
        if k != 3:
            y[700:760] = 1
            attack[700:760] += 2.0
        clients.append({"name": f"C{k + 1}", "train": rng.random((4000, F)).astype(np.float32),
                        "val": rng.random((900, F)).astype(np.float32), "attack": attack,
                        "attack_labels": y})
    return clients


def _run(module, argv, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "load_data", _fake_load)
    monkeypatch.setattr(module, "split_clients", _fake_split)
    out = tmp_path / f"{module.EXPERIMENT}_{len(list(tmp_path.iterdir()))}"
    monkeypatch.setattr(sys, "argv", ["x", "--rounds", "2", "--swa-start", "1",
                                      "--no-register", "--out", str(out), *argv])
    module.main()
    (run_dir,) = out.iterdir()
    return json.loads((run_dir / "results.json").read_text())["results"]


@pytest.mark.filterwarnings("ignore")
def test_flower_fedavg_matches_in_process_and_fedprox_differs(tmp_path, monkeypatch):
    ref = _run(inproc, [], tmp_path, monkeypatch)
    fed = _run(flower, ["--strategy", "fedavg", "--client-cpus", "1"], tmp_path, monkeypatch)
    prox = _run(flower, ["--strategy", "fedprox", "--mu", "1", "--client-cpus", "1"],
                tmp_path, monkeypatch)
    assert fed["swa_val_loss"] == pytest.approx(ref["swa_val_loss"], rel=1e-4)
    assert fed["splits"]["C2-C5 (test)"]["raw_f1"] == pytest.approx(
        ref["splits"]["C2-C5 (test)"]["raw_f1"], abs=1e-3)
    assert prox["swa_val_loss"] != pytest.approx(fed["swa_val_loss"], rel=1e-4)


class _Reply:
    def __init__(self, error=None):
        self.error = error

    def has_error(self):
        return self.error is not None


def test_failed_client_stops_the_run():
    from flwr.app import Error

    ok = [_Reply(), _Reply()]
    assert flower.check_replies(ok, "training") == ok
    with pytest.raises(RuntimeError, match="1 of 3 clients failed during training"):
        flower.check_replies([*ok, _Reply(Error(1, "worker killed; details"))], "training")
