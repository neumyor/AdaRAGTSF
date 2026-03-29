#!/usr/bin/env python3
"""Difficulty-focused comparison between backbone and retrieval-enhanced results.

This module compares two experiment result directories on hard subsets defined by
an external difficulty file. It reports absolute metrics and relative
improvements, and also emits bucketed analysis by difficulty bands.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tools.error_metrics_utils import compute_sample_errors


@dataclass
class SplitBundle:
    pred: np.ndarray
    true: np.ndarray
    indices: np.ndarray


def load_split_bundle(result_dir: Path, split: str) -> SplitBundle:
    pred = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False)
    true = np.load(result_dir / f"{split}_true.npy", allow_pickle=False)
    indices = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    return SplitBundle(pred=pred, true=true, indices=indices)


def load_difficulty(path: Path) -> Dict[int, float]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim == 2 and arr.shape[1] == 2:
        idx = arr[:, 0].astype(np.int64, copy=False)
        val = arr[:, 1].astype(np.float32, copy=False)
        return {int(i): float(v) for i, v in zip(idx.tolist(), val.tolist())}
    if arr.ndim == 1:
        return {int(i): float(v) for i, v in enumerate(arr.astype(np.float32, copy=False).tolist())}
    raise ValueError("difficulty file must be shaped (N,2) or (N,)")


def build_alignment(
    baseline: SplitBundle,
    retrieval: SplitBundle,
    difficulty_map: Dict[int, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align baseline and retrieval arrays by sample index.

    Returns:
        baseline_err, retrieval_err, difficulty, aligned_indices
    """
    base_lookup = {int(idx): i for i, idx in enumerate(baseline.indices.tolist())}
    ret_lookup = {int(idx): i for i, idx in enumerate(retrieval.indices.tolist())}

    common = sorted(set(base_lookup.keys()) & set(ret_lookup.keys()) & set(difficulty_map.keys()))
    if not common:
        raise RuntimeError("No common sample indices between baseline/retrieval/difficulty files")

    b_err = []
    r_err = []
    d_val = []
    aligned_idx = []

    for idx in common:
        bi = base_lookup[idx]
        ri = ret_lookup[idx]

        base_e = float(compute_sample_errors(baseline.pred[bi : bi + 1], baseline.true[bi : bi + 1], metric="mae")[0])
        ret_e = float(compute_sample_errors(retrieval.pred[ri : ri + 1], retrieval.true[ri : ri + 1], metric="mae")[0])

        if not np.isfinite(base_e) or not np.isfinite(ret_e):
            continue

        b_err.append(base_e)
        r_err.append(ret_e)
        d_val.append(float(difficulty_map[idx]))
        aligned_idx.append(int(idx))

    return (
        np.asarray(b_err, dtype=np.float32),
        np.asarray(r_err, dtype=np.float32),
        np.asarray(d_val, dtype=np.float32),
        np.asarray(aligned_idx, dtype=np.int64),
    )


def summarize_gain(base_err: np.ndarray, ret_err: np.ndarray) -> Dict[str, float]:
    base_mae = float(base_err.mean()) if base_err.size else float("nan")
    ret_mae = float(ret_err.mean()) if ret_err.size else float("nan")
    abs_gain = base_mae - ret_mae
    rel_gain_pct = abs_gain / max(base_mae, 1e-12) * 100.0
    return {
        "baseline_mae": base_mae,
        "retrieval_mae": ret_mae,
        "absolute_gain": float(abs_gain),
        "relative_gain_pct": float(rel_gain_pct),
        "num_samples": int(base_err.shape[0]),
    }


def bucket_report(
    base_err: np.ndarray,
    ret_err: np.ndarray,
    difficulty: np.ndarray,
    bucket_edges: List[float],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for left, right in zip(bucket_edges[:-1], bucket_edges[1:]):
        if right >= 1.0:
            mask = (difficulty >= left) & (difficulty <= right)
        else:
            mask = (difficulty >= left) & (difficulty < right)
        if not np.any(mask):
            continue
        row = summarize_gain(base_err[mask], ret_err[mask])
        row.update({"difficulty_left": float(left), "difficulty_right": float(right)})
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Difficulty-focused comparison for backbone vs retrieval model")
    parser.add_argument("--baseline-results", required=True, type=Path, help="Path to baseline results directory")
    parser.add_argument("--retrieval-results", required=True, type=Path, help="Path to retrieval results directory")
    parser.add_argument("--difficulty-file", required=True, type=Path, help="Path to split difficulty file")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to compare")
    parser.add_argument("--hard-threshold", type=float, default=0.8, help="Hard subset threshold")
    parser.add_argument(
        "--bucket-edges",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.5, 0.7, 0.85, 1.0],
        help="Difficulty bucket edges",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional report output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    baseline = load_split_bundle(args.baseline_results, args.split)
    retrieval = load_split_bundle(args.retrieval_results, args.split)
    difficulty_map = load_difficulty(args.difficulty_file)

    base_err, ret_err, difficulty, aligned_indices = build_alignment(baseline, retrieval, difficulty_map)

    hard_mask = difficulty >= float(args.hard_threshold)
    easy_mask = ~hard_mask

    overall = summarize_gain(base_err, ret_err)
    hard = summarize_gain(base_err[hard_mask], ret_err[hard_mask]) if np.any(hard_mask) else {}
    easy = summarize_gain(base_err[easy_mask], ret_err[easy_mask]) if np.any(easy_mask) else {}
    buckets = bucket_report(base_err, ret_err, difficulty, args.bucket_edges)

    report = {
        "split": args.split,
        "hard_threshold": float(args.hard_threshold),
        "aligned_samples": int(aligned_indices.shape[0]),
        "overall": overall,
        "hard_subset": hard,
        "easy_subset": easy,
        "difficulty_buckets": buckets,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Saved report to: {args.output_json}")


if __name__ == "__main__":
    main()
