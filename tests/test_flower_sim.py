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


def _fake_stage_load(raw_dir, rule="S2"):
    rng = np.random.default_rng(2)
    sensors = [f"{kind}{stage}0{i}" for stage in range(1, 7) for i, kind in
               enumerate(("FIT", "LIT"), start=1)]
    features = sensors + [f"d10_{s}" for s in sensors if s.startswith("LIT")]
    n_f = len(features)
    attack = rng.random((2000, n_f)).astype(np.float32)
    y = np.zeros(2000, int)
    for a in (500, 1400):
        y[a:a + 60] = 1
        attack[a:a + 60, :4] += 2.0          # stage 1 and 2 channels
    return {"features": features, "diff_scale": np.ones(6), "diff_lag": 10,
            "train": rng.random((3000, n_f)).astype(np.float32),
            "val": rng.random((900, n_f)).astype(np.float32), "attack": attack,
            "attack_labels": y, "train_timestamps": np.arange(3000),
            "val_timestamps": np.arange(900), "attack_timestamps": np.arange(2000)}


@pytest.mark.filterwarnings("ignore")
def test_flower_stage_split_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(flower, "load_data", _fake_stage_load)
    monkeypatch.setattr(flower, "attack_bounds",
                        lambda ts, n: [(0, 300), (300, 800), (800, 1200), (1200, 1300),
                                       (1300, 2000)])
    out = tmp_path / "stage"
    monkeypatch.setattr(sys, "argv", ["x", "--split", "stage", "--strategy", "fedprox",
                                      "--mu", "0.1", "--rounds", "2", "--swa-start", "1",
                                      "--client-cpus", "1", "--no-register", "--out", str(out)])
    flower.main()
    (run_dir,) = out.iterdir()
    res = json.loads((run_dir / "results.json").read_text())["results"]
    assert set(res["per_stage"]) == {"S1", "S2", "S3+6", "S4", "S5"}
    assert set(res["splits"]) == {"C1 (dev)", "C2-C5 (test)", "C1-C5 (whole file)"}
    assert res["splits"]["C1-C5 (whole file)"]["n_attacks"] == 2
    cfg = json.loads((run_dir / "config.json").read_text())["config"]
    assert cfg["model"] == "StageConvAE" and cfg["split"] == "stage"
    assert cfg["name"] == "Flower FedProx mu0.1 diffc_psb SWA stage-5-S3+6"
