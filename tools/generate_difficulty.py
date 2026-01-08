#!/usr/bin/env python3
"""Utility to compute per-channel and per-sample difficulty scores from forecasting results."""

import argparse
from pathlib import Path
from typing import Dict, Tuple
import os, sys
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)
import numpy as np

from tools.difficulty_utils import min_max_normalize
from tools.error_metrics_utils import compute_sample_channel_errors

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate difficulty files compatible with ConcatRetrievalRA."
    )
    parser.add_argument(
        "--results-dir",
        required=True,
        type=Path,
        help="Directory that contains *_pred.npy, *_true.npy, and *_indices.npy files.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name used in the output file naming pattern {dataset}_{split}_difficulty.npy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/difficulty"),
        help="Directory to store generated difficulty files (default: logs/difficulty).",
    )
    parser.add_argument(
        "--metric",
        choices=["mae", "mse"],
        default="mae",
        help="Per-sample error metric used before normalization (default: mae).",
    )
    return parser.parse_args()


def _load_arrays(results_dir: Path, split: str):
    pred = np.load(results_dir / f"{split}_pred.npy")
    true = np.load(results_dir / f"{split}_true.npy")
    indices = np.load(results_dir / f"{split}_indices.npy")
    if pred.shape != true.shape:
        raise ValueError(f"{split}: pred shape {pred.shape} != true shape {true.shape}")
    if pred.shape[0] != indices.shape[0]:
        raise ValueError(
            f"{split}: sample count mismatch between predictions {pred.shape[0]} and indices {indices.shape[0]}"
        )
    return pred, true, indices


def _summarize_per_sample(channel_scores: np.ndarray) -> np.ndarray:
    """Aggregate channel-wise difficulties into a per-sample summary."""

    if channel_scores.ndim != 2:
        raise ValueError("Channel difficulty tensor must be 2-D for per-sample summary.")
    return channel_scores.mean(axis=1).astype(np.float32, copy=False)


def _save_difficulty(
    output_dir: Path,
    dataset: str,
    split: str,
    indices: np.ndarray,
    per_sample_difficulty: np.ndarray,
    channel_difficulty: np.ndarray,
) -> Tuple[Path, Path]:
    """Persist both per-sample summaries and full channel difficulty matrices."""

    output_dir.mkdir(parents=True, exist_ok=True)
    idx = indices.astype(np.int64, copy=False).reshape(-1, 1)
    payload = np.concatenate([idx, per_sample_difficulty.reshape(-1, 1)], axis=1)

    primary = output_dir / f"{dataset}_{split}_error_difficulty.npy"
    np.save(primary, payload)

    channel_payload = output_dir / f"{dataset}_{split}_error_channel_difficulty.npz"
    np.savez(
        channel_payload,
        indices=indices.astype(np.int64, copy=False),
        channel_difficulty=channel_difficulty.astype(np.float32, copy=False),
    )

    return primary, channel_payload


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results dir not found: {results_dir}")

    summary: Dict[str, Dict[str, object]] = {}
    for split in SPLITS:
        pred, true, indices = _load_arrays(results_dir, split)
        channel_errors = compute_sample_channel_errors(pred, true, args.metric)
        channel_difficulty = min_max_normalize(channel_errors)
        difficulty = _summarize_per_sample(channel_difficulty)
        primary_path, channel_path = _save_difficulty(
            args.output_dir, args.dataset, split, indices, difficulty, channel_difficulty
        )
        summary[split] = {
            "channel_min": float(channel_difficulty.min()) if channel_difficulty.size else 0.0,
            "channel_max": float(channel_difficulty.max()) if channel_difficulty.size else 0.0,
            "sample_min": float(difficulty.min()) if difficulty.size else 0.0,
            "sample_max": float(difficulty.max()) if difficulty.size else 0.0,
            "file": str(primary_path),
            "channel_file": str(channel_path),
        }

    print("Difficulty files generated:")
    for split, stats in summary.items():
        print(
            f"  {split}: channel difficulty[{stats['channel_min']:.3f}, {stats['channel_max']:.3f}] "
            f"sample difficulty[{stats['sample_min']:.3f}, {stats['sample_max']:.3f}]"
        )
        print(f"       summary file -> {stats['file']}")
        print(f"       channel file -> {stats['channel_file']}")


if __name__ == "__main__":
    main()
