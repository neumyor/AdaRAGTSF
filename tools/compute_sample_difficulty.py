#!/usr/bin/env python3
"""Generate per-sample difficulty scores from saved numpy forecasts.

The script expects each split (train/val/test) to provide three arrays under the
results directory:
    * ``{split}_pred.npy``
    * ``{split}_true.npy``
    * ``{split}_indices.npy``

It computes the requested error metric for every sample, pairs it with the
sample index, and writes ``{split}_difficulty.npy`` containing a two-column
array ``[index, difficulty]``. These files can then be consumed when sampling
by difficulty buckets or visualizing hard cases.
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable, Tuple

import numpy as np

MetricPair = Tuple[str, str]

SUPPORTED_METRICS: dict[str, str] = {
    "mae": "mean absolute error",
    "mse": "mean squared error",
    "rmse": "root mean squared error",
}

SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


def _parse_splits(raw: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    for item in raw:
        key = item.strip().lower()
        if not key:
            continue
        if key not in SPLIT_ALIASES:
            raise ValueError(f"Unsupported split name: {item}")
        canonical = SPLIT_ALIASES[key]
        if canonical not in normalized:
            normalized.append(canonical)
    if not normalized:
        raise ValueError("No valid splits provided")
    return normalized


def _resolve_results_dir(args: argparse.Namespace) -> str:
    if args.results_dir:
        target = args.results_dir
    elif args.exp_dir:
        target = os.path.join(args.exp_dir, "results")
    else:
        raise ValueError("Must supply either --exp_dir or --results_dir")
    target = os.path.abspath(os.path.expanduser(target))
    if not os.path.isdir(target):
        raise FileNotFoundError(f"Results directory does not exist: {target}")
    return target


def _load_split_arrays(results_dir: str, prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_path = os.path.join(results_dir, f"{prefix}_pred.npy")
    true_path = os.path.join(results_dir, f"{prefix}_true.npy")
    idx_path = os.path.join(results_dir, f"{prefix}_indices.npy")
    missing = [p for p in (pred_path, true_path, idx_path) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"Split '{prefix}' is missing required files: {', '.join(missing)}"
        )
    preds = np.load(pred_path)
    trues = np.load(true_path)
    indices = np.load(idx_path)
    if preds.shape != trues.shape:
        raise ValueError(
            f"Shape mismatch for split '{prefix}': preds {preds.shape} vs trues {trues.shape}"
        )
    if indices.ndim != 1 or len(indices) != len(preds):
        raise ValueError(
            f"Index file for split '{prefix}' must be one-dimensional with length {len(preds)}"
        )
    return preds, trues, indices.astype(np.int64, copy=False)


def _flatten_for_metric(tensor: np.ndarray) -> np.ndarray:
    return tensor.reshape(tensor.shape[0], -1)


def _compute_error(preds: np.ndarray, trues: np.ndarray, metric: str) -> np.ndarray:
    diff = _flatten_for_metric(preds - trues)
    if metric == "mae":
        errors = np.mean(np.abs(diff), axis=1)
    elif metric == "mse":
        errors = np.mean(diff**2, axis=1)
    elif metric == "rmse":
        errors = np.sqrt(np.mean(diff**2, axis=1))
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    return errors.astype(np.float32)


def _save_difficulty(indices: np.ndarray, errors: np.ndarray, output_path: str, force: bool) -> None:
    if os.path.isfile(output_path) and not force:
        raise FileExistsError(
            f"Destination {output_path} already exists. Pass --force to overwrite."
        )
    payload = np.column_stack((indices.astype(np.int64), errors))
    np.save(output_path, payload)


def _format_metric(metric: str) -> str:
    description = SUPPORTED_METRICS.get(metric, "")
    return f"{metric.upper()} ({description})" if description else metric.upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-sample difficulty scores from saved numpy results"
    )
    parser.add_argument(
        "--exp_dir",
        help="Experiment directory that contains a 'results' subfolder",
    )
    parser.add_argument(
        "--results_dir",
        help="Direct path to the results directory (overrides --exp_dir)",
    )
    parser.add_argument(
        "--output_dir",
        help="Where to write difficulty arrays (defaults to the resolved results dir)",
    )
    parser.add_argument(
        "--metric",
        choices=tuple(SUPPORTED_METRICS.keys()),
        default="mae",
        help="Error metric used to define difficulty",
    )
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated list of splits to process",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing difficulty files",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip splits that do not have prediction files instead of failing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = _resolve_results_dir(args)
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir or results_dir))
    os.makedirs(output_dir, exist_ok=True)

    split_names = [s.strip() for s in args.splits.split(",")]
    splits = _parse_splits(split_names)
    metric_label = _format_metric(args.metric)

    print(f"Using results dir: {results_dir}")
    print(f"Writing outputs to: {output_dir}")
    print(f"Metric: {metric_label}")

    processed: list[MetricPair] = []
    skipped: list[MetricPair] = []

    for split in splits:
        try:
            preds, trues, indices = _load_split_arrays(results_dir, split)
            errors = _compute_error(preds, trues, args.metric)
            output_path = os.path.join(output_dir, f"{split}_difficulty.npy")
            _save_difficulty(indices, errors, output_path, force=args.force)
            processed.append((split, output_path))
            print(f"Saved {split} difficulty to {output_path} (samples={len(errors)})")
        except FileNotFoundError as exc:
            if args.allow_missing:
                skipped.append((split, str(exc)))
                print(f"[skip] {exc}")
                continue
            raise

    if skipped:
        print("\nSkipped splits:")
        for split, reason in skipped:
            print(f"  - {split}: {reason}")

    if not processed:
        raise SystemExit("No splits were processed")


if __name__ == "__main__":
    main()
