"""Config loading, seeding, and the results-directory contract.

Each run writes ``results/<experiment>/<run_id>/`` with ``config.yaml`` (fully
resolved), ``meta.json`` (git commit, seed, model, versions, device, times),
``metrics.json``, and raw artifacts.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import random
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"

_TRACKED_PACKAGES = ("torch", "transformers", "datasets", "numpy", "scipy", "pandas")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config into a plain dict."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path} must be a YAML mapping")
    return cfg


def apply_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of cfg with its ``smoke`` overrides merged in (shallow per key)."""
    cfg = dict(cfg)
    overrides = cfg.pop("smoke", None) or {}
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    cfg["is_smoke"] = True
    return cfg


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def git_commit() -> str:
    """Current git commit hash, with a ``-dirty`` suffix for uncommitted changes."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def default_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


def now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def make_run_dir(experiment: str, run_id: str, root: Path = RESULTS_DIR) -> Path:
    run_dir = root / experiment / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_run_files(
    run_dir: Path,
    cfg: dict[str, Any],
    meta: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> None:
    """Write config.yaml, meta.json, and (if given) metrics.json into run_dir.

    JSON keys are sorted so identical runs produce identical files.
    """
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    if metrics is not None:
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)


def base_meta(seed: int | None, model_id: str | None = None, revision: str | None = None) -> dict:
    return {
        "git_commit": git_commit(),
        "seed": seed,
        "model_id": model_id,
        "model_revision": revision,
        "packages": package_versions(),
        "device": default_device(),
        "start_time": now_iso(),
    }
