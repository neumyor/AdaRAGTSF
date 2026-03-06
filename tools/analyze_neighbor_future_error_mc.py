#!/usr/bin/env python3
"""Analyze neighbor future errors using MC channel difficulty files."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from easydict import EasyDict as edict

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import tools.analyze_neighbor_future_error as base  # noqa: E402
from tools.difficulty_utils import (
    align_records_with_channel_difficulty,
    build_channel_difficulty_lookup,
)


def _derive_default_mc_path(dataset_label: str, split: str) -> Path:
    filename = f"{dataset_label}_{split}_mc_variance_channel_difficulty.npz"
    return Path(PROJECT_ROOT) / "logs" / "mc_difficulty" / filename


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neighbor future vs. MC variance difficulty correlation analyzer",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.path.join(PROJECT_ROOT, "cache", "retrieval"),
        help="Directory to store/reuse retrieval caches",
    )
    parser.add_argument("--topk", type=int, default=5, help="Top-k neighbors kept in retrieval caches")
    parser.add_argument("--kb-stride", type=int, default=4, help="Stride for knowledge base subsampling")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for dataset dataloader")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument(
        "--dataset",
        choices=list(base.DATASET_BUILDERS.keys()),
        default="weather",
        help="Dataset configuration to analyze",
    )
    parser.add_argument(
        "--model-type",
        choices=["full_sequence", "tail_focus", "pacf"],
        default="full_sequence",
        help="Embedding strategy for retrieval",
    )
    parser.add_argument(
        "--tail-steps",
        type=int,
        default=32,
        help="Tail steps used when --model-type=tail_focus",
    )
    parser.add_argument(
        "--subset-steps",
        default="",
        help="Comma-separated indices when using step_subset embedding (unused otherwise)",
    )
    parser.add_argument("--channel-idx", type=int, default=-1, help="Channel to inspect (-1 for all channels)")
    parser.add_argument("--neighbor-topk", type=int, default=5, help="Neighbor count to average for futures")
    parser.add_argument(
        "--error-metric",
        choices=["mse", "mae"],
        default="mse",
        help="Error metric between neighbor future and ground truth future",
    )
    parser.add_argument(
        "--mc-difficulty-path",
        default=None,
        help=(
            "Explicit path to {dataset}_{split}_mc_variance_channel_difficulty.npz; "
            "if omitted the script derives it from --mc-dataset-label and --mc-split"
        ),
    )
    parser.add_argument(
        "--mc-dataset-label",
        default="weather",
        help="Dataset label embedded in MC difficulty filenames (used when --mc-difficulty-path is not set)",
    )
    parser.add_argument(
        "--mc-split",
        default="test",
        help="Split label embedded in MC difficulty filenames (default: test)",
    )
    parser.add_argument(
        "--plot-dir",
        default=os.path.join(PROJECT_ROOT, "logs", "retrieval_analysis"),
        help="Directory to save scatter plot output",
    )
    parser.add_argument(
        "--result-dir",
        default=None,
        help="Directory containing test_pred.npy/test_true.npy/test_indices.npy for the reference model",
    )
    parser.add_argument(
        "--alignment-samples",
        type=int,
        default=128,
        help="Number of random samples to check when verifying dataset alignment",
    )
    parser.add_argument(
        "--viz-top",
        type=int,
        default=5,
        help="Visualize this many neighbor-better channel samples (0 disables qualitative plots)",
    )
    return parser.parse_args()


def _resolve_mc_difficulty_path(args: argparse.Namespace) -> Path:
    if args.mc_difficulty_path:
        path = Path(args.mc_difficulty_path)
    else:
        path = _derive_default_mc_path(args.mc_dataset_label, args.mc_split)
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"MC channel difficulty file not found: {path}. "
            "Pass --mc-difficulty-path explicitly or adjust --mc-dataset-label/--mc-split."
        )
    return path


def main() -> None:
    args = parse_cli_args()

    builder_cfg = edict(
        {
            "cache_dir": args.cache_dir,
            "topk": args.topk,
            "model_type": args.model_type,
            "kb_stride": args.kb_stride,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "dataset": args.dataset,
            "tail_steps": args.tail_steps,
            "subset_steps": args.subset_steps,
        }
    )

    builder, _, _, test_set = base.get_retrieval_builder(builder_cfg)
    if args.channel_idx >= 0:
        target_channels = [int(args.channel_idx)]
    else:
        target_channels = list(range(int(builder.channels)))

    model_preds = None
    test_trues = None
    test_indices = None
    model_channel_errors = None
    if args.result_dir:
        model_preds, test_trues, test_indices = base.load_model_predictions(
            args.result_dir,
            expected_len=len(test_set),
        )
        model_channel_errors = base.compute_sample_channel_errors(
            model_preds, test_trues, metric=args.error_metric
        )
        base.check_dataset_alignment(
            test_dataset=test_set,
            indices=test_indices,
            trues=test_trues,
            sample_count=args.alignment_samples,
        )

    print("Computing neighbor-averaged future errors ...")
    raw_records = base.compute_neighbor_future_errors(
        builder=builder,
        test_dataset=test_set,
        channel_indices=target_channels,
        neighbor_k=args.neighbor_topk,
        metric=args.error_metric,
        model_predictions=model_preds,
        model_channel_errors=model_channel_errors,
    )
    base.summarize_records(raw_records)

    mc_path = _resolve_mc_difficulty_path(args)
    difficulty_lookup = build_channel_difficulty_lookup(mc_path)
    aligned_rows = align_records_with_channel_difficulty(raw_records, difficulty_lookup)
    if not aligned_rows:
        raise RuntimeError("No overlapping samples between computed errors and MC difficulty scores.")

    errors = np.array([row["error"] for row in aligned_rows], dtype=np.float32)
    difficulties = np.array([row["difficulty"] for row in aligned_rows], dtype=np.float32)
    delta_errors = np.array([row.get("delta_error", np.nan) for row in aligned_rows], dtype=np.float32)

    corr = (
        float(np.corrcoef(difficulties[np.isfinite(errors)], errors[np.isfinite(errors)])[0, 1])
        if np.count_nonzero(np.isfinite(errors)) > 1
        else float("nan")
    )
    print(f"Aligned sample-channel pairs: {errors.size} | Neighbor~MC difficulty r={corr:.4f}")

    difficulty_delta_lookup: Dict[Tuple[int, int], Tuple[float, float]] = {
        (int(row["sample_idx"]), int(row["channel_idx"])): (
            float(row["difficulty"]),
            float(row.get("delta_error", float("nan"))),
        )
        for row in aligned_rows
        if np.isfinite(row.get("difficulty", float("nan")))
        and np.isfinite(row.get("delta_error", float("nan")))
    }

    finite_delta = delta_errors[np.isfinite(delta_errors)]
    neighbor_ratio_label = None
    if finite_delta.size > 0:
        neighbor_better = np.count_nonzero(finite_delta < 0.0)
        ratio = neighbor_better / finite_delta.size
        neighbor_ratio_label = f"Neighbor mean better than model prediction: {ratio * 100:.1f}%"

    base.plot_metric_vs_difficulty(
        errors,
        difficulties,
        args.plot_dir,
        "neighbor_future_error_vs_mc_difficulty.png",
        "Neighbor future error (per-channel)",
    )
    base.plot_metric_vs_difficulty(
        delta_errors,
        difficulties,
        args.plot_dir,
        "neighbor_minus_model_error_vs_mc_difficulty.png",
        "Neighbor - model error (per-channel)",
        legend_label=neighbor_ratio_label,
    )

    high_mask = difficulties > 0.7
    if np.count_nonzero(high_mask) >= 3:
        subset_delta = delta_errors[high_mask]
        subset_diff = difficulties[high_mask]
        finite_subset = subset_delta[np.isfinite(subset_delta)]
        annotation = None
        subset_ratio_label = None
        if finite_subset.size > 0:
            neighbor_better = np.count_nonzero(finite_subset < 0.0)
            ratio = neighbor_better / finite_subset.size
            annotation = f"Neighbors better: {neighbor_better}/{finite_subset.size} ({ratio:.1%})"
            subset_ratio_label = f"Neighbors mean better than model prediction: {ratio * 100:.1f}%"
        base.plot_metric_vs_difficulty(
            subset_delta,
            subset_diff,
            args.plot_dir,
            "neighbor_minus_model_error_high_mc_difficulty.png",
            "Neighbor - model error (MC difficulty>0.7, per-channel)",
            annotation=annotation,
            legend_label=subset_ratio_label,
        )
    else:
        print("Fewer than 3 samples exceed MC difficulty > 0.7; skipping high-difficulty plot.")

    if args.viz_top > 0:
        better_records = [
            row
            for row in raw_records
            if np.isfinite(row.get("delta_error", float("nan"))) and row["delta_error"] < 0.0
        ]
        better_records.sort(key=lambda row: row["delta_error"])
        base.visualize_neighbor_improvement_examples(
            builder=builder,
            records=better_records,
            neighbor_k=args.neighbor_topk,
            output_dir=args.plot_dir,
            model_predictions=model_preds,
            max_examples=args.viz_top,
            scatter_difficulties=difficulties,
            scatter_delta_errors=delta_errors,
            difficulty_lookup=difficulty_delta_lookup,
        )


if __name__ == "__main__":
    main()
