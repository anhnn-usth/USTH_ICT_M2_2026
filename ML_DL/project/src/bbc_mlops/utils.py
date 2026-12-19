"""Shared utility helpers for seeding, paths, JSON/YAML I/O, and Hydra config resolution."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

# Resolve project root and Hydra conf directory regardless of how a script is invoked
# (works for both `python -m bbc_mlops.train` and `python src/bbc_mlops/train.py`).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = str(PROJECT_ROOT / "conf")


def set_global_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for deterministic runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    """Create directory (including parents) if it does not exist and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(payload: dict[str, Any] | list[Any], path: str | Path) -> Path:
    """Write a JSON payload with stable formatting and UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_json(path: str | Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_resolved_config(cfg: DictConfig, path: str | Path) -> Path:
    """Persist the fully resolved Hydra configuration alongside run artifacts."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    return target


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the current working directory if not absolute."""
    p = Path(path)
    return p if p.is_absolute() else Path.cwd() / p
