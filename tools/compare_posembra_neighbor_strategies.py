#!/usr/bin/env python3
"""Compare neighbor-averaged future errors across PosembRA retrieval strategies."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

DEFAULT_BASE = (
    Path(PROJECT_ROOT)
    / "logs"
    / "PosEmbRA_PatchTST"
    / "ettm1"
)
DEFAULT_PATTERNS = ("pacf", "full_sequence", "tail_focus")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute neighbor-mean future error vs ground truth for multiple experiments.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE,
        help="Directory containing PosembRA PatchTST traffic experiments (default: logs/PosEmbRA_PatchTST/traffic).",
    )
    parser.add_argument(
        "--metric",
        choices=["mse", "mae"],
        default="mse",
        help="Error metric between neighbor mean and ground-truth future (default: mse).",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of neighbor futures to average from test_neighbor_fut.npy (default: 5).",
    )
    parser.add_argument(
        "--patterns",
        nargs="*",
        default=list(DEFAULT_PATTERNS),
        help="Substrings that identify experiment directories for each retrieval strategy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the comparison table as CSV.",
    )
    return parser.parse_args()


def _find_experiments(base_dir: Path, patterns: List[str]) -> Dict[str, Path]:
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base directory not found: {base_dir}")
    resolved: Dict[str, Path] = {}
    for entry in sorted(base_dir.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        for pattern in patterns:
            if pattern in name:
                resolved[pattern] = entry
    missing = [pat for pat in patterns if pat not in resolved]
    if missing:
        print(f"[warn] Missing patterns: {', '.join(missing)}")
    return resolved


def _load_results(exp_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    results_dir = exp_dir / "results"
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory missing: {results_dir}")
    true_path = results_dir / "test_true.npy"
    neighbor_path = results_dir / "test_neighbor_fut.npy"
    if not true_path.exists() or not neighbor_path.exists():
        raise FileNotFoundError(
            f"Required npy files not found under {results_dir}; expected test_true.npy and test_neighbor_fut.npy"
        )
    test_true = np.load(true_path)
    neighbor_fut = np.load(neighbor_path)
    return test_true.astype(np.float32, copy=False), neighbor_fut.astype(np.float32, copy=False)


def _align_shapes(neighbor_mean: np.ndarray, test_true: np.ndarray) -> np.ndarray:
    if neighbor_mean.shape == test_true.shape:
        return neighbor_mean
    if neighbor_mean.ndim == 3 and test_true.ndim == 3:
        # Attempt to transpose channels and steps if they are swapped.
        transposed = np.transpose(neighbor_mean, (0, 2, 1))
        if transposed.shape == test_true.shape:
            return transposed
    raise ValueError(
        f"Neighbor mean shape {neighbor_mean.shape} does not match test_true shape {test_true.shape}."
    )


def _compute_error(metric: str, neighbor_mean: np.ndarray, test_true: np.ndarray) -> np.ndarray:
    diff = neighbor_mean - test_true
    if metric == "mse":
        return np.mean(diff ** 2, axis=(1, 2))
    return np.mean(np.abs(diff), axis=(1, 2))


def evaluate_strategy(exp_dir: Path, metric: str, topk: int) -> Dict[str, float]:
    test_true, neighbor_fut = _load_results(exp_dir)
    if neighbor_fut.ndim < 3:
        raise ValueError(f"neighbor_fut array must be at least 3-D, got {neighbor_fut.shape}")

    if neighbor_fut.ndim == test_true.ndim:
        neighbor_mean = neighbor_fut
        use_k = 1
    else:
        neighbor_count = neighbor_fut.shape[1]
        use_k = min(topk, neighbor_count)
        if use_k <= 0:
            raise ValueError(f"Neighbor future array has invalid top-k dimension: {neighbor_fut.shape}")
        neighbor_subset = neighbor_fut[:, :use_k]
        neighbor_mean = neighbor_subset.mean(axis=1)
    neighbor_mean = _align_shapes(neighbor_mean, test_true)
    per_sample_error = _compute_error(metric, neighbor_mean, test_true)
    return {
        "samples": float(per_sample_error.size),
        "mean_error": float(per_sample_error.mean()),
        "median_error": float(np.median(per_sample_error)),
        "std_error": float(per_sample_error.std()),
        "topk": float(use_k),
    }


def write_csv(rows: Dict[str, Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["strategy", "samples", "topk", "mean_error", "median_error", "std_error"]
    with path.open("w", encoding="utf-8") as fout:
        fout.write(",".join(headers) + "\n")
        for strategy, stats in rows.items():
            fout.write(
                f"{strategy},{int(stats['samples'])},{int(stats['topk'])},{stats['mean_error']:.6f},"
                f"{stats['median_error']:.6f},{stats['std_error']:.6f}\n"
            )
    print(f"Saved comparison table to {path}")


def main() -> None:
    args = parse_args()
    experiments = _find_experiments(args.base_dir.expanduser().resolve(), args.patterns)
    if not experiments:
        raise RuntimeError("No experiment directories matched the provided patterns.")

    summary: Dict[str, Dict[str, float]] = {}
    for strategy, exp_dir in experiments.items():
        print(f"[info] Evaluating strategy '{strategy}' at {exp_dir}")
        stats = evaluate_strategy(exp_dir, metric=args.metric, topk=args.topk)
        summary[strategy] = stats
        print(
            f"    samples={int(stats['samples'])} topk={int(stats['topk'])} "
            f"mean={stats['mean_error']:.6f} median={stats['median_error']:.6f} std={stats['std_error']:.6f}"
        )

    if args.output:
        write_csv(summary, args.output)


if __name__ == "__main__":
    main()
