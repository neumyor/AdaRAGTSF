#!/usr/bin/env python3
"""Plot sample-level prediction errors against difficulty scores."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize how per-sample prediction error correlates with difficulty scores."
    )
    parser.add_argument(
        "--results-dir",
        required=True,
        type=Path,
        help="Directory that contains *_pred.npy, *_true.npy, and *_indices.npy artifacts for a split.",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="test",
        help="Data split to visualize (default: test).",
    )
    parser.add_argument(
        "--difficulty-file",
        required=True,
        type=Path,
        help="Path to {dataset}_{split}_phaseformer_difficulty.npy produced by generate_difficulty.py.",
    )
    parser.add_argument(
        "--metric",
        choices=["mae", "mse"],
        default="mae",
        help="Error metric applied before plotting (default: mae).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output image path. Defaults to <results-dir>/<split>_error_vs_difficulty.png.",
    )
    parser.add_argument(
        "--point-size",
        type=int,
        default=14,
        help="Scatter point size (default: 14).",
    )
    return parser.parse_args()


def _load_arrays(results_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.load(results_dir / f"{split}_pred.npy")
    true = np.load(results_dir / f"{split}_true.npy")
    indices = np.load(results_dir / f"{split}_indices.npy").astype(np.int64)
    if pred.shape != true.shape:
        raise ValueError(f"{split}: pred shape {pred.shape} != true shape {true.shape}")
    if pred.shape[0] != indices.shape[0]:
        raise ValueError(
            f"{split}: sample count mismatch between predictions {pred.shape[0]} and indices {indices.shape[0]}"
        )
    return pred.astype(np.float32), true.astype(np.float32), indices


def _per_sample_error(pred: np.ndarray, true: np.ndarray, metric: str) -> np.ndarray:
    diff = pred - true
    reduce_axes = tuple(range(1, diff.ndim))
    if metric == "mae":
        errors = np.mean(np.abs(diff), axis=reduce_axes)
    else:
        errors = np.mean(diff ** 2, axis=reduce_axes)
    return errors.astype(np.float32)


def _load_difficulty(path: Path) -> Dict[int, float]:
    payload = np.load(path)
    if payload.ndim != 2 or payload.shape[1] != 2:
        raise ValueError(f"Difficulty file {path} must be Nx2 array of [index, score].")
    lookup = {int(idx): float(score) for idx, score in payload}
    if not lookup:
        raise RuntimeError(f"Difficulty file {path} is empty")
    return lookup


def _align(indices: np.ndarray, errors: np.ndarray, difficulty: Dict[int, float]) -> Tuple[np.ndarray, np.ndarray]:
    matched_errors = []
    matched_difficulty = []
    for sample_idx, err in zip(indices, errors):
        if not np.isfinite(err):
            continue
        score = difficulty.get(int(sample_idx))
        if score is None or not np.isfinite(score):
            continue
        matched_errors.append(float(err))
        matched_difficulty.append(float(score))
    if not matched_errors:
        raise RuntimeError("No overlapping samples between predictions and difficulty scores.")
    return np.asarray(matched_errors, dtype=np.float32), np.asarray(matched_difficulty, dtype=np.float32)


def _plot(errors: np.ndarray,
          difficulty: np.ndarray,
          args: argparse.Namespace) -> Path:
    corr = float(np.corrcoef(difficulty, errors)[0, 1]) if errors.size > 1 else float("nan")
    output_path = args.output or (args.results_dir / f"{args.split}_error_vs_difficulty.png")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.scatter(difficulty, errors, s=args.point_size, alpha=0.65, color="#377eb8")
    ax.set_xlabel("Difficulty score")
    ax.set_ylabel(f"{args.split} {args.metric.upper()} error")
    ax.set_title(f"Error vs difficulty | r={corr:.3f} | n={errors.size}")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(
        f"Saved scatter plot with {errors.size} samples to {output_path} (corr={corr:.4f})."
    )
    return output_path


def main() -> None:
    args = parse_args()
    preds, trues, indices = _load_arrays(args.results_dir.expanduser().resolve(), args.split)
    errors = _per_sample_error(preds, trues, args.metric)
    difficulty_lookup = _load_difficulty(args.difficulty_file.expanduser().resolve())
    matched_errors, matched_difficulty = _align(indices, errors, difficulty_lookup)
    _plot(matched_errors, matched_difficulty, args)


if __name__ == "__main__":
    main()
