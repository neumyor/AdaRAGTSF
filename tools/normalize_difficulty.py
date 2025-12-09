#!/usr/bin/env python3
"""Normalize raw difficulty arrays to the [0, 1] range.

The legacy ``*_difficulty.npy`` files store two columns per sample:
    1. Sample index within the dataset split.
    2. An error metric (e.g., MAE) describing the sample difficulty.

This script replicates the normalization previously performed inside
``ConcatRetrievalRA`` by computing a global min/max across every requested
split, scaling each error to ``(value - min) / (max - min)``, and writing a new
``*_difficulty_normalized.npy`` file that preserves the original row order.

Example:
    python tools/normalize_difficulty.py \
        --results-dir logs/exp_x/results \
        --splits train,val,test
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np

EPS = 1e-6
DEFAULT_SPLITS = ("train", "val", "test")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Normalize per-sample difficulty scores")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory that contains *_difficulty.npy and *_indices.npy files",
    )
    parser.add_argument(
        "--output-dir",
        help="Destination for normalized files (defaults to --results-dir)",
    )
    parser.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="Comma-separated list of splits to process",
    )
    parser.add_argument(
        "--input-suffix",
        default="difficulty",
        help="Suffix used by the raw difficulty files (without .npy)",
    )
    parser.add_argument(
        "--output-suffix",
        default="difficulty_normalized",
        help="Suffix for the normalized difficulty files (without .npy)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing normalized files",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=EPS,
        help="Numerical epsilon used when computing 1/(max-min)",
    )
    return parser.parse_args()


def _parse_split_list(raw: str) -> List[str]:
    splits: List[str] = []
    for token in raw.split(','):
        token = token.strip()
        if not token:
            continue
        splits.append(token)
    if not splits:
        raise ValueError("No valid splits provided")
    return splits


def _load_difficulty(results_dir: str, split: str, suffix: str) -> np.ndarray:
    prefix_map = {"train": "train", "valid": "val", "test": "test"}
    prefix = prefix_map.get(split, split)
    path = os.path.join(results_dir, f"{prefix}_{suffix}.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing difficulty file: {path}")
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(
            f"Difficulty file '{path}' must have at least 2 columns (index + metric)"
        )
    return arr


def _load_indices(results_dir: str, split: str) -> np.ndarray:
    prefix_map = {"train": "train", "valid": "val", "test": "test"}
    prefix = prefix_map.get(split, split)
    path = os.path.join(results_dir, f"{prefix}_indices.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing indices file: {path}")
    indices = np.load(path, allow_pickle=False)
    if indices.ndim != 1:
        raise ValueError(f"Indices array '{path}' must be one-dimensional")
    return indices.astype(np.int64, copy=False)


def main() -> None:
    args = parse_args()
    results_dir = os.path.abspath(os.path.expanduser(args.results_dir))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir or results_dir))
    os.makedirs(output_dir, exist_ok=True)

    splits = _parse_split_list(args.splits)

    # First pass: gather all error values to compute global statistics.
    raw_payloads: Dict[str, Dict[str, np.ndarray]] = {}
    all_errors: List[np.ndarray] = []
    for split in splits:
        diff_arr = _load_difficulty(results_dir, split, args.input_suffix)
        idx_arr = _load_indices(results_dir, split)
        if diff_arr.shape[0] != idx_arr.shape[0]:
            raise ValueError(
                f"Index length mismatch for split '{split}': difficulty rows={diff_arr.shape[0]} vs indices={idx_arr.shape[0]}"
            )
        # Treat the first column as indices when it matches the provided array.
        first_col = diff_arr[:, 0]
        if not np.array_equal(first_col.astype(np.int64), idx_arr):
            raise ValueError(
                f"Index column mismatch for split '{split}'. Ensure the raw difficulty"
                " file is aligned with {split}_indices.npy."
            )
        errors = diff_arr[:, 1].astype(np.float64, copy=False)
        raw_payloads[split] = {"indices": idx_arr, "errors": errors}
        all_errors.append(errors)

    concatenated = np.concatenate(all_errors)
    global_min = float(concatenated.min())
    global_max = float(concatenated.max())
    denom = max(global_max - global_min, args.eps)

    for split in splits:
        payload = raw_payloads[split]
        normalized = (payload["errors"] - global_min) / denom
        normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
        out_arr = np.column_stack((payload["indices"], normalized))
        out_path = os.path.join(output_dir, f"{split}_{args.output_suffix}.npy")
        if os.path.isfile(out_path) and not args.force:
            raise FileExistsError(
                f"Destination {out_path} already exists. Use --force to overwrite."
            )
        np.save(out_path, out_arr)
        print(
            f"Saved normalized difficulty for split '{split}' -> {out_path} (min={normalized.min():.4f}, max={normalized.max():.4f})"
        )


if __name__ == "__main__":
    main()
