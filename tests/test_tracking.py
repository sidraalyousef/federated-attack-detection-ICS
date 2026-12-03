import csv
import json

import numpy as np
import pandas as pd
import pytest

from experiments.backfill_tensorboard import backfill
from experiments.lstm_ae_per_sensor_error import read_run_config
from experiments.summarize import summarize
from src.federated.fedavg import client_seed, run_fedavg
from src.models import LinearAE, train_ae
from src.tracking import latest_run, start_run, to_jsonable


def _start(tmp_path, name="test run", register=True, config=None, seed=0):
    return start_run("exp", name, config or {"lr": 0.1}, seed=seed,
                     base_dir=tmp_path / "out", registry_dir=tmp_path / "registry",
                     register=register, console=False)


def _events(folder):
    return list((folder / "tb").glob("events.out.tfevents.*"))


def test_identical_runs_get_separate_folders(tmp_path):
    with _start(tmp_path) as a:
        pass
    with _start(tmp_path) as b:
        pass
    assert a.dir != b.dir
    assert a.dir.parent == b.dir.parent == tmp_path / "out"
    assert a.id.endswith(a.id[-4:]) and "_test-run_seed0_" in a.id


def test_run_writes_all_files(tmp_path):
    with _start(tmp_path, config={"lr": 0.1, "split": "time"}, seed=3) as run:
        run.logger.info("hello")
        run.log_metrics(1, {"train/loss": 0.5, "val/loss": 0.7})
        run.log_metrics(2, {"train/loss": 0.4})
        run.log_metrics(0, {"test/raw_f1": 0.9})
        run.finish({"pooled": {"raw_f1": 0.9}})

    cfg = json.loads((run.dir / "config.json").read_text())
    assert cfg["config"] == {"lr": 0.1, "split": "time"}
    assert cfg["seed"] == 3
    assert {"commit", "branch", "uncommitted_changes"} <= set(cfg["git"])
    assert {"python", "numpy", "torch", "flwr"} <= set(cfg["versions"])
    assert "command" in cfg and "started_at" in cfg

    with open(run.dir / "metrics.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["step", "name", "value"]
    assert ["2", "train/loss", "0.4"] in rows and len(rows) == 5

    res = json.loads((run.dir / "results.json").read_text())
    assert res["status"] == "completed" and res["runtime_seconds"] >= 0
    assert res["results"]["pooled"]["raw_f1"] == 0.9

    assert "hello" in (run.dir / "run.log").read_text()
    assert _events(run.dir)

    reg = json.loads((tmp_path / "registry" / f"{run.id}.json").read_text())
    assert reg["run_id"] == run.id and reg["experiment"] == "exp"
    assert reg["name"] == "test run" and reg["seed"] == 3
    assert reg["config"]["split"] == "time" and reg["results"]["pooled"]["raw_f1"] == 0.9
    assert "commit" in reg["git"]


def test_nan_and_numpy_values_serialize(tmp_path):
    results = {"f1": np.float32(0.5), "n": np.int64(7), "auroc": float("nan"),
               "np_nan": np.float64("nan"), "inf": float("inf"), "ok": np.bool_(True),
               "pak": {0.1: 0.3, 50: np.float64(0.2)}, "list": np.array([1, 2])}
    with _start(tmp_path) as run:
        run.finish(results)
    res = json.loads((run.dir / "results.json").read_text())["results"]
    assert res["f1"] == 0.5 and res["n"] == 7 and res["ok"] is True
    assert res["auroc"] is None and res["np_nan"] is None and res["inf"] is None
    assert res["pak"] == {"0.1": 0.3, "50": 0.2}
    assert res["list"] == [1, 2]
    reg = json.loads((tmp_path / "registry" / f"{run.id}.json").read_text())
    assert "list" not in reg["results"]  # no arrays in the registry
    assert reg["results"]["auroc"] is None
    assert to_jsonable({"x": [np.float32(1.5), float("nan")]}) == {"x": [1.5, None]}


def test_registry_has_no_absolute_paths(tmp_path):
    absolute = str((tmp_path / "data" / "raw").resolve())
    with _start(tmp_path, config={"raw_dir": absolute}) as run:
        run.finish({})
    text = (tmp_path / "registry" / f"{run.id}.json").read_text()
    assert absolute not in text and str(tmp_path) not in text


def test_failed_run_is_marked_and_not_registered(tmp_path):
    run = _start(tmp_path)
    with pytest.raises(RuntimeError, match="boom"), run:
        run.log_metrics(1, {"train/loss": 1.0})
        raise RuntimeError("boom")
    res = json.loads((run.dir / "results.json").read_text())
    assert res["status"] == "failed" and "boom" in res["results"]["error"]
    assert not (tmp_path / "registry").exists()
    assert "boom" in (run.dir / "run.log").read_text()
    with pytest.raises(FileNotFoundError):
        latest_run(tmp_path / "out")  # failed runs are not "completed"


def test_register_false_writes_no_registry_file(tmp_path):
    with _start(tmp_path, register=False) as run:
        run.finish({"x": 1})
    assert (run.dir / "results.json").is_file()
    assert not (tmp_path / "registry").exists()


def test_no_duplicate_log_handlers(tmp_path):
    runs = []
    for _ in range(3):
        with _start(tmp_path) as run:
            run.logger.info("line")
            assert len(run.logger.handlers) == 1  # file only (console=False)
        runs.append(run)
    for run in runs:
        assert run.logger.handlers == []
        assert (run.dir / "run.log").read_text().count("line") == 1


def test_latest_run_and_filter(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_run(tmp_path / "nothing")
    with _start(tmp_path, config={"drop_drifting": False}) as a:
        pass
    with _start(tmp_path, config={"drop_drifting": True}) as b:
        pass
    assert latest_run(tmp_path / "out") == b.dir
    assert latest_run(tmp_path / "out", where=lambda c: not c["drop_drifting"]) == a.dir


def test_read_run_config_old_and_new_layout(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "config.json").write_text(json.dumps({"hidden": 32, "excluded": ["P201"]}))
    assert read_run_config(old)["hidden"] == 32
    with _start(tmp_path, config={"hidden": 128}) as run:
        pass
    assert read_run_config(run.dir) == {"hidden": 128}
    assert read_run_config(tmp_path / "missing") == {}


def test_summarize_reads_registry(tmp_path):
    with _start(tmp_path, config={"split": "time", "n_clients": 5}) as run:
        run.finish({"pooled": {"raw_f1": 0.25, "pa_f1": 0.3, "auroc": float("nan"),
                               "n_segments_detected": 3, "n_segments": 4}})
    with _start(tmp_path, name="fed") as fed:
        fed.finish({"final_val_loss": 0.1})
    table = summarize(tmp_path / "registry")
    assert len(table) == 2
    row = table.set_index("name").loc["test run"]
    assert row["raw_f1"] == 0.25 and row["attacks_detected"] == "3/4"
    assert row["split"] == "time" and row["clients"] == 5
    assert pd.isna(row["auroc"])
    assert table.set_index("name").loc["fed"].isna()["raw_f1"]


def test_backfill_writes_only_tb(tmp_path):
    folder = tmp_path / "old"
    folder.mkdir()
    (folder / "history.csv").write_text("epoch,train_loss,val_loss,seconds\n1,0.5,0.6,1.0\n2,0.4,0.5,1.1\n")
    before = {p.name for p in folder.iterdir()}
    backfill(folder)
    assert {p.name for p in folder.iterdir()} == before | {"tb"}
    assert _events(folder)
    with pytest.raises(FileExistsError):
        backfill(folder)


# ---- training callback and FedAvg

def _windows(n=40, window=60, features=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, window, features)).astype(np.float32)


def test_on_epoch_called_once_per_epoch_and_does_not_change_training():
    import torch
    w = _windows()
    torch.manual_seed(0)
    plain = train_ae(LinearAE(3, 60, latent=4), w, epochs=3, batch_size=16,
                     val_windows=w[:10], device="cpu", verbose=False)
    seen = []
    torch.manual_seed(0)
    hooked = train_ae(LinearAE(3, 60, latent=4), w, epochs=3, batch_size=16,
                      val_windows=w[:10], device="cpu", verbose=False, on_epoch=seen.append)
    assert [r["epoch"] for r in seen] == [1, 2, 3]
    assert seen == hooked
    assert [r["train_loss"] for r in plain] == [r["train_loss"] for r in hooked]
    assert [r["val_loss"] for r in plain] == [r["val_loss"] for r in hooked]


def test_epoch_logger_writes_names(tmp_path):
    w = _windows()
    with _start(tmp_path) as run:
        train_ae(LinearAE(3, 60, latent=4), w, epochs=2, batch_size=16, val_windows=w[:10],
                 device="cpu", verbose=False, on_epoch=run.epoch_logger())
    with open(run.dir / "metrics.csv", newline="") as f:
        names = [(r["step"], r["name"]) for r in csv.DictReader(f)]
    for step in ("1", "2"):
        for name in ("train/loss", "val/loss", "train/seconds"):
            assert (step, name) in names


def _clients():
    rng = np.random.default_rng(1)
    return [{"name": f"C{k}", "train": rng.random((300, 3)).astype(np.float32),
             "val": rng.random((80, 3)).astype(np.float32)} for k in (1, 2)]


def test_client_seed_keeps_seed0_round_numbers():
    assert [client_seed(0, r) for r in (1, 2, 3)] == [1, 2, 3]
    assert client_seed(1, 1) != client_seed(0, 1)


def test_run_fedavg_is_reproducible_and_logs_every_round(tmp_path):
    clients = _clients()
    _, h1, _ = run_fedavg(clients, rounds=3, verbose=False, seed=5)
    with _start(tmp_path) as run:
        params, h2, _ = run_fedavg(clients, rounds=3, verbose=False, seed=5, run=run)
    assert h1 == h2
    _, h3, _ = run_fedavg(clients, rounds=3, verbose=False, seed=6)
    assert h3 != h1
    assert isinstance(params, list)
    with open(run.dir / "metrics.csv", newline="") as f:
        names = {(int(r["step"]), r["name"]) for r in csv.DictReader(f)}
    for rnd in (1, 2, 3):
        for name in ("fed/val_loss", "fed/val_loss/C1", "fed/val_loss/C2"):
            assert (rnd, name) in names
    assert _events(run.dir)
