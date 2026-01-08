"""Utility helpers for loading experiment artifacts in RAFLib."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import json
import numpy as np
import torch

__all__ = [
    "resolve_path",
    "load_numpy",
    "load_prediction_bundle",
    "locate_args_file",
    "load_args_dict",
    "load_checkpoint",
]


def resolve_path(path_like: Any) -> Path:
    """Return a resolved Path instance for any string / Path input."""
    if isinstance(path_like, Path):
        return path_like.expanduser().resolve()
    return Path(str(path_like)).expanduser().resolve()


def load_numpy(path_like: Any, allow_pickle: bool = False) -> np.ndarray:
    """Safely load a numpy array ensuring the file exists."""
    path = resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"Missing numpy file: {path}")
    return np.load(path, allow_pickle=allow_pickle)


def _bundle_path(result_dir: Path, split: str, suffix: str) -> Path:
    return result_dir / f"{split}_{suffix}.npy"


def load_prediction_bundle(result_dir: Any, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (pred, true, indices) numpy bundles for a split from a results directory."""
    split = split.lower()
    base = resolve_path(result_dir)
    pred = load_numpy(_bundle_path(base, split, "pred"))
    true = load_numpy(_bundle_path(base, split, "true"))
    indices = load_numpy(_bundle_path(base, split, "indices"))
    return pred, true, indices


_ARGS_FILENAMES: Tuple[str, ...] = (
    "exp_args.json",
    "args.json",
    "config.json",
    "args.yaml",
)


def locate_args_file(exp_dir: Any, extra_candidates: Optional[Iterable[str]] = None) -> Optional[Path]:
    """Return the first argument/config file detected inside an experiment directory."""
    exp_path = resolve_path(exp_dir)
    candidates = list(_ARGS_FILENAMES)
    if extra_candidates:
        candidates = [*extra_candidates, *candidates]
    for name in candidates:
        candidate = exp_path / name
        if candidate.exists():
            return candidate
    return None


def load_args_dict(exp_dir: Any) -> Dict[str, Any]:
    """Load experiment arguments as a dictionary; supports JSON and minimal YAML."""
    args_file = locate_args_file(exp_dir)
    if args_file is None:
        raise FileNotFoundError(f"No args/config file found under {exp_dir}")
    if args_file.suffix.lower() in {".json"}:
        return json.loads(args_file.read_text())
    if args_file.suffix.lower() in {".yml", ".yaml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to read YAML config files.") from exc
        return yaml.safe_load(args_file.read_text())
    raise ValueError(f"Unsupported config format: {args_file}")


def load_checkpoint(checkpoint_path: Any, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """torch.load wrapper that surfaces a helpful error when the checkpoint is missing."""
    path = resolve_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)
