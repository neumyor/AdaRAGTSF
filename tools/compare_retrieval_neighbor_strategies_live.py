#!/usr/bin/env python3
"""Compare CausalRetrievalBuilder neighbor errors across multiple strategies using shared configs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from easydict import EasyDict as edict
from tqdm import tqdm

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import tools.analyze_neighbor_future_error as base  # noqa: E402

DEFAULT_STRATEGIES = ("full_sequence", "tail_focus", "pacf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build CausalRetrievalBuilder instances with identical KB settings but different strategies "
            "and compare neighbor future errors against the ground-truth future."
        )
    )
    parser.add_argument("--cache-dir", default=os.path.join(PROJECT_ROOT, "cache", "retrieval"), help="Retrieval cache root")
    parser.add_argument("--topk", type=int, default=10, help="Top-k neighbors stored in KB caches")
    parser.add_argument("--kb-stride", type=int, default=16, help="Stride used to subsample KB entries")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for dataset loaders")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument(
        "--dataset",
        choices=list(base.DATASET_BUILDERS.keys()),
        default="traffic_top30",
        help="Dataset configuration reused across strategies",
    )
    parser.add_argument(
        "--tail-steps",
        type=int,
        default=64,
        help="Tail steps when comparing tail_focus strategies",
    )
    parser.add_argument(
        "--subset-steps",
        default="",
        help="Comma-separated indices when including step_subset strategies",
    )
    parser.add_argument(
        "--channel-idx",
        type=int,
        default=-1,
        help="Optional channel filter (-1 evaluates all channels)",
    )
    parser.add_argument(
        "--neighbor-topk",
        type=int,
        default=5,
        help="Number of retrieved neighbors averaged during evaluation",
    )
    parser.add_argument(
        "--error-metric",
        choices=["mse", "mae"],
        default="mse",
        help="Error metric between neighbor future mean and ground-truth future",
    )
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=list(DEFAULT_STRATEGIES),
        help="List of retrieval strategies to compare (e.g., full_sequence tail_focus pacf)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV file to store comparison statistics",
    )
    return parser.parse_args()


def _build_base_cfg(args: argparse.Namespace) -> edict:
    return edict(
        {
            "cache_dir": args.cache_dir,
            "topk": args.topk,
            "model_type": "full_sequence",  # placeholder overwritten per strategy
            "kb_stride": args.kb_stride,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "dataset": args.dataset,
            "tail_steps": args.tail_steps,
            "subset_steps": args.subset_steps,
        }
    )


def _summarize_metric(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {
            "mean_error": float("nan"),
            "median_error": float("nan"),
            "std_error": float("nan"),
            "min_error": float("nan"),
            "max_error": float("nan"),
        }
    return {
        "mean_error": float(values.mean()),
        "median_error": float(np.median(values)),
        "std_error": float(values.std()),
        "min_error": float(values.min()),
        "max_error": float(values.max()),
    }


def _metric_error(pred: np.ndarray, target: np.ndarray, metric: str) -> float:
    diff = pred - target
    if metric == "mse":
        return float(np.mean(diff ** 2))
    return float(np.mean(np.abs(diff)))


def _pearson_corr(pred: np.ndarray, target: np.ndarray) -> float:
    a = np.asarray(pred, dtype=np.float32).reshape(-1)
    b = np.asarray(target, dtype=np.float32).reshape(-1)
    if a.size < 2 or b.size < 2:
        return float("nan")
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a < 1e-8 or std_b < 1e-8:
        return float("nan")
    corr = np.corrcoef(a, b)[0, 1]
    return float(corr)


def compute_neighbor_error_and_corr(
    builder,
    test_dataset,
    channel_indices: List[int],
    neighbor_k: int,
    metric: str,
):
    if not getattr(builder, "_prepared", False):  # pylint: disable=protected-access
        raise RuntimeError("Builder must be prepared before evaluation.")

    dataset_len = len(test_dataset)
    errors: List[float] = []
    correlations: List[float] = []

    for sample_idx in tqdm(range(dataset_len), desc="Neighbor stats", total=dataset_len):
        for channel_idx in channel_indices:
            bundle = builder.get_sample_with_neighbors(
                split="test",
                sample_idx=sample_idx,
                channel_idx=channel_idx,
                topk=neighbor_k,
            )
            sample_future = base._tensor_to_numpy(bundle["sample"]["future_channel"])  # pylint: disable=protected-access
            sample_history = base._tensor_to_numpy(bundle["sample"]["history_channel"])  # pylint: disable=protected-access
            sample_mean, sample_scale, sample_last = base._history_statistics(sample_history)  # pylint: disable=protected-access

            normalized_futures = []
            for neighbor in bundle["neighbors"]:
                if "future_channel" in neighbor:
                    neighbor_future = base._tensor_to_numpy(neighbor["future_channel"])  # pylint: disable=protected-access
                    normalized_futures.append(base._normalize_future_shape(neighbor_future))  # pylint: disable=protected-access

            if normalized_futures:
                stacked = np.stack(normalized_futures, axis=0)
                mean_normalized = stacked.mean(axis=0)
                mean_future = base._denormalize_future_shape(  # pylint: disable=protected-access
                    mean_normalized,
                    sample_mean,
                    sample_scale,
                    sample_last,
                )
                err = _metric_error(mean_future, sample_future, metric)
                corr = _pearson_corr(mean_future, sample_future)
            else:
                err = float("nan")
                corr = float("nan")

            errors.append(err)
            correlations.append(corr)

    return np.asarray(errors, dtype=np.float32), np.asarray(correlations, dtype=np.float32), len(errors)


def evaluate_strategy(strategy: str, base_cfg: edict, args: argparse.Namespace) -> Dict[str, float]:
    cfg = edict(base_cfg.copy())
    cfg.model_type = strategy
    if strategy == "tail_focus":
        cfg.tail_steps = args.tail_steps
    if strategy == "step_subset":
        if not args.subset_steps:
            raise ValueError("step_subset strategy requires --subset-steps")
        cfg.subset_steps = args.subset_steps

    print(f"\n[info] Building CausalRetrievalBuilder for strategy '{strategy}'")
    builder, _, _, test_set = base.get_retrieval_builder(cfg)

    if args.channel_idx >= 0:
        channel_indices = [int(args.channel_idx)]
    else:
        channel_indices = list(range(int(builder.channels)))

    errors, correlations, record_count = compute_neighbor_error_and_corr(
        builder,
        test_set,
        channel_indices,
        args.neighbor_topk,
        args.error_metric,
    )

    finite_errors = errors[np.isfinite(errors)]
    finite_corr = correlations[np.isfinite(correlations)]
    error_stats = _summarize_metric(finite_errors)
    corr_stats = _summarize_metric(finite_corr)
    stats: Dict[str, float] = {}
    stats.update(
        {
            "strategy": strategy,
            "records": record_count,
            "finite_records": int(finite_errors.size),
            "finite_corr": int(finite_corr.size),
            "channels": len(channel_indices),
            "neighbor_topk": args.neighbor_topk,
            "mean_error": error_stats["mean_error"],
            "median_error": error_stats["median_error"],
            "std_error": error_stats["std_error"],
            "min_error": error_stats["min_error"],
            "max_error": error_stats["max_error"],
            "mean_corr": corr_stats["mean_error"],
            "median_corr": corr_stats["median_error"],
            "std_corr": corr_stats["std_error"],
            "min_corr": corr_stats["min_error"],
            "max_corr": corr_stats["max_error"],
        }
    )
    return stats


def write_csv(rows: List[Dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "strategy",
        "records",
        "finite_records",
        "channels",
        "neighbor_topk",
        "finite_corr",
        "mean_error",
        "median_error",
        "std_error",
        "min_error",
        "max_error",
        "mean_corr",
        "median_corr",
        "std_corr",
        "min_corr",
        "max_corr",
    ]
    with path.open("w", encoding="utf-8") as fout:
        fout.write(",".join(headers) + "\n")
        for row in rows:
            fout.write(
                f"{row['strategy']},{row['records']},{row['finite_records']},{row['channels']},{row['neighbor_topk']},{row['finite_corr']},"
                f"{row['mean_error']:.6f},{row['median_error']:.6f},{row['std_error']:.6f},"
                f"{row['min_error']:.6f},{row['max_error']:.6f},"
                f"{row['mean_corr']:.6f},{row['median_corr']:.6f},{row['std_corr']:.6f},"
                f"{row['min_corr']:.6f},{row['max_corr']:.6f}\n"
            )
    print(f"Saved CSV comparison to {path}")


def main() -> None:
    args = parse_args()
    if not args.strategies:
        raise ValueError("Provide at least one retrieval strategy via --strategies.")

    base_cfg = _build_base_cfg(args)
    summaries: List[Dict[str, float]] = []
    for strategy in args.strategies:
        stats = evaluate_strategy(strategy, base_cfg, args)
        summaries.append(stats)
        print(
            f"[summary] {strategy}: records={stats['records']} finite={stats['finite_records']} "
            f"mean={stats['mean_error']:.6f} median={stats['median_error']:.6f} std={stats['std_error']:.6f} "
            f"corr_mean={stats['mean_corr']:.4f} corr_median={stats['median_corr']:.4f}"
        )

    if args.output:
        write_csv(summaries, args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
