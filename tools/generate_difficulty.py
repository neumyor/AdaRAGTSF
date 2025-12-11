#!/usr/bin/env python3
"""Utility to compute sample-level difficulty scores from forecasting results."""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np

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


def _per_sample_error(pred: np.ndarray, true: np.ndarray, metric: str) -> np.ndarray:
    diff = pred - true
    if metric == "mae":
        errors = np.mean(np.abs(diff), axis=tuple(range(1, diff.ndim)))
    else:
        errors = np.mean(diff ** 2, axis=tuple(range(1, diff.ndim)))
    return errors.astype(np.float32)


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    v_min = float(values.min())
    v_max = float(values.max())
    if np.isclose(v_min, v_max):
        return np.zeros_like(values, dtype=np.float32)
    normalized = (values - v_min) / (v_max - v_min)
    clipped = np.clip(normalized, 0.0, 1.0)
    return clipped.astype(np.float32)


def _save_difficulty(
    output_dir: Path,
    dataset: str,
    split: str,
    indices: np.ndarray,
    difficulty: np.ndarray,
) -> Path:
    """Persist difficulty arrays using the primary naming scheme."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = np.stack(
        [indices.astype(np.int64, copy=False), difficulty.astype(np.float32, copy=False)],
        axis=1,
    )

    primary = output_dir / f"{dataset}_{split}_phaseformer_difficulty.npy"

    np.save(primary, payload)

    return primary


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results dir not found: {results_dir}")

    summary: Dict[str, Dict[str, float]] = {}
    for split in SPLITS:
        pred, true, indices = _load_arrays(results_dir, split)
        errors = _per_sample_error(pred, true, args.metric)
        difficulty = _min_max_normalize(errors)
        primary_path = _save_difficulty(
            args.output_dir, args.dataset, split, indices, difficulty
        )
        summary[split] = {
            "min_error": float(errors.min()) if errors.size else 0.0,
            "max_error": float(errors.max()) if errors.size else 0.0,
            "min_difficulty": float(difficulty.min()) if difficulty.size else 0.0,
            "max_difficulty": float(difficulty.max()) if difficulty.size else 0.0,
            "file": str(primary_path),
        }

    print("Difficulty files generated:")
    for split, stats in summary.items():
        print(
            f"  {split}: error[{stats['min_error']:.6f}, {stats['max_error']:.6f}] "
            f"difficulty[{stats['min_difficulty']:.3f}, {stats['max_difficulty']:.3f}] -> {stats['file']}"
        )


if __name__ == "__main__":
    main()
