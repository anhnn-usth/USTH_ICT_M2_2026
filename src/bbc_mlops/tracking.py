"""Experiment tracking helpers linking Git, DVC, Hydra, and MLflow with local fallback."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import socket
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mlflow
import yaml
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def git_sha(short: bool = True) -> str:
    """Return current Git commit SHA, or 'no-git' if unavailable."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def git_branch() -> str:
    """Return active Git branch name (or detached HEAD tag/commit)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_is_dirty() -> bool:
    """Return True if tracked files have uncommitted modifications."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], stderr=subprocess.DEVNULL
        )
        return bool(out.decode().strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def data_hash(path: str | Path, dvc_lock_path: str | Path = "dvc.lock") -> str:
    """Return the DVC MD5 hash for a dataset, checking `.dvc`, `dvc.lock`, then raw bytes."""
    data_path = Path(path)
    pointer = Path(f"{data_path}.dvc")
    if pointer.exists():
        content = pointer.read_text(encoding="utf-8")
        match = re.search(r"md5:\s*([0-9a-f]{32})", content)
        if match:
            return match.group(1)

    lock_file = Path(dvc_lock_path)
    if lock_file.exists():
        try:
            lock_data = yaml.safe_load(lock_file.read_text(encoding="utf-8")) or {}
            target_str = data_path.as_posix()
            for stage in (lock_data.get("stages") or {}).values():
                for section in ("deps", "outs"):
                    for entry in stage.get(section) or []:
                        if entry.get("path") == target_str and entry.get("md5"):
                            return str(entry["md5"])
        except Exception:  # pragma: no cover - defensive fallback
            pass

    if data_path.exists():
        return hashlib.md5(data_path.read_bytes()).hexdigest()
    return "missing"


def flatten(d: dict[str, Any], prefix: str = "", max_len: int = 480) -> dict[str, str | int | float | bool]:
    """Flatten nested dictionaries into dot-separated keys suitable for `mlflow.log_params`."""
    flat: dict[str, str | int | float | bool] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}.", max_len=max_len))
        elif isinstance(value, (list, tuple)):
            text = ",".join(str(v) for v in value)
            flat[name] = text[:max_len]
        elif value is None:
            flat[name] = "null"
        elif isinstance(value, (bool, int, float)):
            flat[name] = value
        else:
            flat[name] = str(value)[:max_len]
    return flat


def resolve_mlflow_uri(
    tracking_uri: str,
    fallback_uri: str,
    timeout: float = 1.5,
) -> tuple[str, bool]:
    """Check if an HTTP(S) MLflow server is reachable; return fallback URI if not."""
    if tracking_uri.startswith(("http://", "https://")):
        parsed = urlparse(tracking_uri)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return tracking_uri, False
        except OSError:
            logger.warning(
                "MLflow server at %s is unreachable; falling back to local URI %s",
                tracking_uri,
                fallback_uri,
            )
            return fallback_uri, True
    return tracking_uri, False


def setup_mlflow(cfg: DictConfig) -> tuple[str, bool]:
    """Initialize MLflow tracking URI and experiment with automatic local fallback."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    active_uri, used_fallback = resolve_mlflow_uri(
        tracking_uri=str(cfg.mlflow.tracking_uri),
        fallback_uri=str(cfg.mlflow.fallback_tracking_uri),
        timeout=float(cfg.mlflow.connect_timeout_sec),
    )
    mlflow.set_tracking_uri(active_uri)
    mlflow.set_experiment(str(cfg.mlflow.experiment_name))
    return active_uri, used_fallback


def build_traceability_tags(
    cfg: DictConfig,
    stage: str,
    used_fallback: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build MLflow tags tying each run back to exact Git commit and DVC data version."""
    tags: dict[str, str] = {
        "git_sha": git_sha(short=True),
        "git_sha_full": git_sha(short=False),
        "git_branch": git_branch(),
        "git_dirty": str(git_is_dirty()).lower(),
        "data_path": str(cfg.data.raw_path),
        "data_hash": data_hash(cfg.data.raw_path),
        "preprocessing": str(cfg.preprocessing.name),
        "model_name": str(cfg.model.name),
        "stage": stage,
        "mlflow_fallback": str(used_fallback).lower(),
    }
    if extra:
        for k, v in extra.items():
            tags[str(k)] = str(v)
    return tags
