#!/usr/bin/env python3
"""Generate per-sample improvement labels comparing two experiment result folders."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from tools.data_io_utils import load_prediction_bundle
from tools.error_metrics_utils import compute_sample_channel_errors

DEFAULT_SPLITS = ("train", "val", "test")
_EPS = 1e-8


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare experiment A vs B per sample and export improvement labels.",
    )
    parser.add_argument("--exp-a-dir", required=True, help="Result directory for experiment A.")
    parser.add_argument("--exp-b-dir", required=True, help="Result directory for experiment B.")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=list(DEFAULT_SPLITS),
        help=f"Dataset splits to process (default: {DEFAULT_SPLITS}).",
    )
    parser.add_argument(
        "--metric",
        choices=["mae", "mse", "rmse"],
        default="mse",
        help="Per-sample error metric used for comparison.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the JSONL file that will store per-sample improvement records.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON (useful for debugging; default is compact).",
    )
    return parser.parse_args()


def _sort_indices_and_errors(indices: np.ndarray, errors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(indices)
    return indices[order], errors[order, ...]


def _load_split_channel_errors(result_dir: str, split: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    preds, trues, indices = load_prediction_bundle(result_dir, split)
    errors = compute_sample_channel_errors(preds, trues, metric=metric)
    return indices.astype(np.int64, copy=False), errors.astype(np.float32, copy=False)


def _relative_improvement(err_a: np.ndarray, err_b: np.ndarray) -> np.ndarray:
    err_a = np.asarray(err_a, dtype=np.float32)
    err_b = np.asarray(err_b, dtype=np.float32)
    denom = np.where(np.isclose(err_b, 0.0), _EPS, err_b)
    return (err_b - err_a) / denom


def _export_records(
    exp_a_dir: str,
    exp_b_dir: str,
    splits: List[str],
    metric: str,
    output_path: str,
    pretty: bool,
) -> None:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    write_mode = "w"
    with out_file.open(write_mode, encoding="utf-8") as fout:
        for split in splits:
            print(f"Processing split '{split}' ...")
            idx_a, err_a = _load_split_channel_errors(exp_a_dir, split, metric)
            idx_b, err_b = _load_split_channel_errors(exp_b_dir, split, metric)

            idx_a, err_a = _sort_indices_and_errors(idx_a, err_a)
            idx_b, err_b = _sort_indices_and_errors(idx_b, err_b)

            if idx_a.shape != idx_b.shape or not np.array_equal(idx_a, idx_b):
                raise ValueError(f"Indices mismatch for split '{split}'.")

            for sample_idx, ea_vec, eb_vec in zip(idx_a.tolist(), err_a, err_b):
                rel = _relative_improvement(ea_vec, eb_vec)
                binary_rel = (rel > 0.05).astype(np.float32)
                record: Dict[str, object] = {
                    "split": split,
                    "sample_idx": int(sample_idx),
                    "metric": metric,
                    "channel_relative_improvement": binary_rel.tolist(),
                }
                json.dump(record, fout, ensure_ascii=False, indent=2 if pretty else None)
                fout.write("\n")
    print(f"Saved records to {out_file}.")


def main() -> None:
    args = _parse_args()

    _export_records(
        exp_a_dir=args.exp_a_dir,
        exp_b_dir=args.exp_b_dir,
        splits=args.splits,
        metric=args.metric,
        output_path=args.output,
        pretty=args.pretty,
    )


if __name__ == "__main__":
    main()
