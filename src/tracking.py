"""Small experiment tracker: one folder per run, a log file, metrics, TensorBoard.

Every run gets a fresh folder (never reused)::

    experiments/<experiment>/outputs/<run_id>/    # gitignored
        config.json   config, seed, command line, git commit/branch, versions
        metrics.csv   long format: step, name, value
        results.json  final results, status, runtime
        run.log       everything the run logged
        tb/           TensorBoard event files

and, when the run completes, a small summary in the registry::

    experiments/registry/<run_id>.json            # committed, one file per run

``run_id`` = ``YYYYMMDD-HHMMSS_<name-slug>_seed<seed>_<4 hex>``.

Usage::

    with start_run("conv_ae_centralized", "ConvAE centralized", config, seed=0) as run:
        run.logger.info("training ...")
        run.log_metrics(epoch, {"train/loss": 0.01, "val/loss": 0.02})
        run.finish({"pooled": {...}})

An exception inside the ``with`` block marks the run ``failed``, writes no
registry file and is re-raised.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_DIR = Path("experiments/registry")


# --------------------------------------------------------------------------- helpers

def slugify(text: str) -> str:
    """Lower-case, ASCII letters/digits separated by single dashes."""
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "run"


def to_jsonable(obj):
    """Plain-Python copy of ``obj`` for ``json.dump``.

    NumPy scalars/arrays become Python numbers/lists, NaN and +-inf become
    ``None``, dict keys become strings, paths become strings, pandas objects
    become dicts (``DataFrame`` by row).
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict"):  # pandas
        try:
            return to_jsonable(obj.to_dict(orient="index"))
        except TypeError:
            return to_jsonable(obj.to_dict())
    return str(obj)


def _strip_for_registry(obj):
    """Registry copy: drop arrays, make absolute paths relative to the repo."""
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, Mapping):
        return {k: _strip_for_registry(v) for k, v in obj.items()
                if not isinstance(v, np.ndarray)}
    if isinstance(obj, (list, tuple)):
        return [_strip_for_registry(v) for v in obj]
    if isinstance(obj, (str, Path)):
        s = str(obj)
        if len(s) < 512 and ("/" in s or "\\" in s) and Path(s).is_absolute():
            p = Path(s)
            try:
                return p.resolve().relative_to(REPO_ROOT).as_posix()
            except ValueError:
                return p.name
        return obj
    return obj


def scalars(values: Mapping, prefix: str = "") -> dict:
    """The real-number entries of ``values``, keys prefixed (e.g. ``"test/"``).
    Nested dicts, strings and arrays are skipped."""
    out = {}
    for k, v in values.items():
        if isinstance(v, (bool, np.bool_)):
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            out[f"{prefix}{k}"] = float(v)
    return out


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], check=False, cwd=REPO_ROOT, capture_output=True,
                           text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info() -> dict:
    """Commit, branch and whether the working tree has uncommitted changes.
    ``None`` values when git (or the repository) is not available. Registry
    files are ignored for the uncommitted check, since every run adds one."""
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    dirty = None
    if status is not None:
        dirty = any(line and "experiments/registry/" not in line.replace("\\", "/")
                    for line in status.splitlines())
    return {"commit": commit, "branch": branch, "uncommitted_changes": dirty}


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def versions() -> dict:
    import platform
    return {"python": platform.python_version(), "numpy": _version("numpy"),
            "torch": _version("torch"), "flwr": _version("flwr")}


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False),
                    encoding="utf-8")


# --------------------------------------------------------------------------- run

class Run:
    """One tracked run. Create it with :func:`start_run`."""

    def __init__(self, experiment: str, name: str, config: Mapping, seed: int,
                 run_dir: Path, registry_dir: Path, register: bool, console: bool = True):
        self.experiment = experiment
        self.name = name
        self.seed = seed
        self.config = dict(config)
        self.dir = run_dir
        self.id = run_dir.name
        self.registry_dir = Path(registry_dir)
        self.register = register
        self.status = "running"
        self._t0 = time.perf_counter()
        self.started_at = datetime.now().isoformat(timespec="microseconds")
        self.git = git_info()
        self.versions = versions()

        _write_json(self.dir / "config.json", {
            "run_id": self.id, "experiment": experiment, "name": name, "seed": seed,
            "config": self.config, "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
            "started_at": self.started_at, "git": self.git, "versions": self.versions,
        })
        with open(self.dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "name", "value"])

        self.logger = logging.getLogger(f"tracking.{self.id}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for h in list(self.logger.handlers):  # never stack handlers
            self.logger.removeHandler(h)
        if console:
            stream = logging.StreamHandler(sys.stdout)
            stream.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(stream)
        logfile = logging.FileHandler(self.dir / "run.log", encoding="utf-8")
        logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(logfile)

        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=str(self.dir / "tb"))
        self.logger.info(f"run {self.id} -> {self.dir}")

    # ---- logging
    def log_metrics(self, step: int, values: Mapping) -> None:
        """Append ``values`` (name -> number) at ``step`` to metrics.csv and TensorBoard.
        ``None`` values are skipped."""
        rows = [(int(step), str(k), float(v)) for k, v in values.items() if v is not None]
        with open(self.dir / "metrics.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        for _, k, v in rows:
            self.writer.add_scalar(k, v, int(step))
        self.writer.flush()

    def epoch_logger(self, prefix: str = "", echo: bool = True) -> Callable[[dict], None]:
        """``on_epoch`` callback for ``train_ae``: logs ``train/loss``,
        ``val/loss`` (if present) and ``train/seconds`` at step = epoch. With
        ``echo`` it also writes the usual epoch line to the log (call
        ``train_ae`` with ``verbose=False`` then, so it is not printed twice)."""
        def on_epoch(row: dict) -> None:
            if echo:
                val = f"  val {row['val_loss']:.6f}" if "val_loss" in row else ""
                self.logger.info(f"epoch {row['epoch']:3d}  train {row['train_loss']:.6f}"
                                 f"{val}  ({row.get('seconds')} s)")
            vals = {f"{prefix}train/loss": row["train_loss"],
                    f"{prefix}train/seconds": row.get("seconds")}
            if "val_loss" in row:
                vals[f"{prefix}val/loss"] = row["val_loss"]
            self.log_metrics(row["epoch"], vals)
        return on_epoch

    # ---- end
    def _close(self) -> None:
        self.writer.close()
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)

    def finish(self, results: Mapping | None = None, status: str = "completed") -> None:
        """Write results.json, close the writer and log file, and (if ``register``
        and the run did not fail) write the registry file. Safe to call once."""
        if self.status != "running":
            return
        self.status = status
        runtime = round(time.perf_counter() - self._t0, 1)
        finished_at = datetime.now().isoformat(timespec="microseconds")
        results = dict(results or {})
        _write_json(self.dir / "results.json", {
            "run_id": self.id, "status": status, "started_at": self.started_at,
            "finished_at": finished_at, "runtime_seconds": runtime, "results": results})
        self.logger.info(f"run {self.id} {status} ({runtime} s)")
        self._close()
        if self.register and status != "failed":
            self.registry_dir.mkdir(parents=True, exist_ok=True)
            _write_json(self.registry_dir / f"{self.id}.json", _strip_for_registry({
                "run_id": self.id, "experiment": self.experiment, "name": self.name,
                "seed": self.seed, "status": status, "started_at": self.started_at,
                "runtime_seconds": runtime, "git": self.git, "versions": self.versions,
                "config": to_jsonable(_strip_for_registry(self.config)),
                "results": to_jsonable(_strip_for_registry(results))}))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            if self.status == "running":
                try:
                    self.logger.exception("run failed")
                finally:
                    self.finish({"error": f"{exc_type.__name__}: {exc}"}, status="failed")
            return False
        self.finish()
        return False


def start_run(experiment: str, name: str, config: Mapping, seed: int,
              base_dir: str | Path | None = None,
              registry_dir: str | Path = REGISTRY_DIR, register: bool = True,
              console: bool = True) -> Run:
    """Create a new run folder under ``base_dir`` (default
    ``experiments/<experiment>/outputs``) and return a :class:`Run`.

    ``register=False`` skips the registry file (quick checks). ``console=False``
    writes the log to ``run.log`` only."""
    base = Path(base_dir) if base_dir is not None else Path("experiments") / experiment / "outputs"
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    while True:
        run_id = f"{stamp}_{slugify(name)}_seed{seed}_{secrets.token_hex(2)}"
        run_dir = base / run_id
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    return Run(experiment, name, config, seed, run_dir, Path(registry_dir), register,
               console)


def latest_run(base_dir: str | Path,
               where: Callable[[dict], bool] | None = None) -> Path:
    """Newest completed run folder in ``base_dir``.

    ``where`` (optional) gets the run's ``config.json`` ``config`` dict and
    returns whether the run qualifies. Raises ``FileNotFoundError`` if no
    completed run matches.
    """
    base = Path(base_dir)
    found = []
    for d in base.iterdir() if base.is_dir() else ():
        res, cfg = d / "results.json", d / "config.json"
        if not (res.is_file() and cfg.is_file()):
            continue
        try:
            r = json.loads(res.read_text(encoding="utf-8"))
            c = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("status") != "completed":
            continue
        if where is not None and not where(c.get("config", {})):
            continue
        found.append((r.get("finished_at", ""), d))
    if not found:
        extra = " matching the requested settings" if where is not None else ""
        raise FileNotFoundError(f"no completed run{extra} in {base}; run the experiment "
                                "first or pass the run folder explicitly")
    return max(found)[1]
