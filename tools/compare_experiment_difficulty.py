"""Compare two experiment result directories with channel-level difficulty correlation."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, NamedTuple, Tuple

import matplotlib.pyplot as plt
import numpy as np

import os, sys
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)
from tools.data_io_utils import load_prediction_bundle
from tools.difficulty_utils import (
    align_records_with_channel_difficulty,
    build_channel_difficulty_lookup,
)
from tools.error_metrics_utils import compare_models, compute_sample_channel_errors


class ChannelAlignment(NamedTuple):
    samples: np.ndarray
    channels: np.ndarray
    err_a: np.ndarray
    err_b: np.ndarray
    difficulty: np.ndarray


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Contrast two experiments and visualize error deltas vs. sample difficulty.",
    )
    parser.add_argument("--exp-a-dir", required=True, help="Result directory for experiment A (treated as primary).")
    parser.add_argument("--exp-b-dir", required=True, help="Result directory for experiment B (treated as baseline).")
    parser.add_argument("--exp-a-label", default=None, help="Optional label for experiment A in output plots.")
    parser.add_argument("--exp-b-label", default=None, help="Optional label for experiment B in output plots.")
    parser.add_argument("--difficulty-path", required=True, help="NPY/NPZ file containing sample difficulty scores.")
    parser.add_argument(
        "--metric",
        choices=["mae", "mse", "rmse"],
        default="mse",
        help="Per-sample error metric used for comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/retrieval_analysis",
        help="Directory where plot artifacts will be written.",
    )
    parser.add_argument(
        "--plot-name",
        default="error_difference_vs_difficulty.png",
        help="Filename for the scatter plot.",
    )
    return parser.parse_args()


def _load_experiment_channel_errors(result_dir: str, split: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    preds, trues, indices = load_prediction_bundle(result_dir, split)
    channel_errors = compute_sample_channel_errors(preds, trues, metric=metric)
    return indices.astype(np.int64, copy=False), channel_errors


def _sort_indices_and_errors(indices: np.ndarray, channel_errors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(indices)
    return indices[order], channel_errors[order]


def _ensure_matching_indices(indices_a: np.ndarray, indices_b: np.ndarray) -> np.ndarray:
    if indices_a.shape != indices_b.shape:
        raise ValueError(
            f"Result bundles have different batch sizes: {indices_a.shape[0]} vs {indices_b.shape[0]}."
        )
    if not np.array_equal(indices_a, indices_b):
        mismatch = np.nonzero(indices_a != indices_b)[0]
        preview = mismatch[:5]
        raise ValueError(
            "Test indices differ between experiments. First mismatches at positions: "
            + ", ".join(str(int(pos)) for pos in preview)
        )
    return indices_a.astype(np.int64, copy=False)


def _align_sample_channel_difficulty(
    sample_indices: np.ndarray,
    channel_errors_a: np.ndarray,
    channel_errors_b: np.ndarray,
    difficulty_path: str,
) -> ChannelAlignment:
    lookup = build_channel_difficulty_lookup(difficulty_path)
    requested_samples = set(int(idx) for idx in sample_indices.tolist())
    available_samples = set(lookup.keys())
    missing_samples = len(requested_samples - available_samples)

    if lookup:
        sample_any = next(iter(lookup.values()))
        width = sample_any.shape[0]
        expected = channel_errors_a.shape[1]
        if width != expected:
            raise ValueError(
                f"Channel difficulty width {width} does not match prediction channels {expected}."
            )

    num_channels = channel_errors_a.shape[1]
    records: list[dict[str, float | int]] = []
    for row_idx, sample_idx in enumerate(sample_indices.tolist()):
        for channel_idx in range(num_channels):
            records.append(
                {
                    "sample_idx": int(sample_idx),
                    "channel_idx": int(channel_idx),
                    "err_a": float(channel_errors_a[row_idx, channel_idx]),
                    "err_b": float(channel_errors_b[row_idx, channel_idx]),
                }
            )

    enriched = align_records_with_channel_difficulty(
        records,
        lookup,
        error_key="err_a",
        score_field="difficulty",
        require_finite_error=False,
    )

    per_sample = []
    per_channel = []
    per_err_a = []
    per_err_b = []
    per_difficulty = []
    skipped_channels = 0

    for row in enriched:
        score = float(row["difficulty"])
        err_a = float(row["err_a"])
        err_b = float(row["err_b"])
        if not (np.isfinite(err_a) and np.isfinite(err_b)):
            skipped_channels += 1
            continue
        per_sample.append(int(row["sample_idx"]))
        per_channel.append(int(row["channel_idx"]))
        per_err_a.append(err_a)
        per_err_b.append(err_b)
        per_difficulty.append(score)

    if not per_sample:
        raise RuntimeError("No overlapping channel entries between experiments and difficulty scores.")

    if missing_samples:
        print(
            f"Warning: difficulty missing for {missing_samples} samples; all channels skipped for those entries."
        )
    if skipped_channels:
        print(f"Warning: skipped {skipped_channels} sample-channel pairs due to NaNs or invalid scores.")

    return ChannelAlignment(
        samples=np.asarray(per_sample, dtype=np.int64),
        channels=np.asarray(per_channel, dtype=np.int64),
        err_a=np.asarray(per_err_a, dtype=np.float32),
        err_b=np.asarray(per_err_b, dtype=np.float32),
        difficulty=np.asarray(per_difficulty, dtype=np.float32),
    )


def _summarize(label: str, errors: np.ndarray) -> None:
    finite = errors[np.isfinite(errors)]
    if finite.size == 0:
        print(f"{label}: no finite error values found.")
        return
    print(
        f"{label}: count={finite.size} | mean={np.mean(finite):.6f} | median={np.median(finite):.6f} | "
        f"min={np.min(finite):.6f} | max={np.max(finite):.6f}"
    )


def _plot_split_delta_scatter(
    payloads: list[tuple[str, np.ndarray, np.ndarray]],
    output_dir: str,
    filename: str,
    x_label: str,
    y_label: str,
    title: str,
    exp_a_label: str,
    zero_annotation: str | None = None,
) -> Path:
    if not payloads:
        raise RuntimeError("No split payloads provided for delta scatter plot.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig, axes = plt.subplots(1, len(payloads), figsize=(6.2 * len(payloads), 4.6), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    for ax, (split_name, deltas, difficulty) in zip(axes, payloads):
        mask = np.isfinite(deltas) & np.isfinite(difficulty)
        if np.count_nonzero(mask) < 3:
            raise RuntimeError(f"Need at least three finite samples to plot delta vs difficulty for split '{split_name}'.")
        filtered_delta = deltas[mask]
        filtered_diff = difficulty[mask]
        corr = float(np.corrcoef(filtered_diff, filtered_delta)[0, 1])
        better_ratio = np.count_nonzero(filtered_delta > 0.0) / filtered_delta.size
        ax.scatter(filtered_diff, filtered_delta, s=14, alpha=0.7, edgecolors="none")
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if zero_annotation:
            ax.text(
                0.02,
                0.96,
                zero_annotation,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                bbox={"facecolor": "#FAFAFA", "edgecolor": "#CCCCCC", "boxstyle": "round,pad=0.3"},
            )
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.set_title(
            f"{split_name} | r={corr:.3f} | {exp_a_label} better={better_ratio * 100:.1f}%",
            fontsize=10,
        )

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved split scatter plot to {out_path}.")
    return out_path


def _plot_split_metric_scatter(
    payloads: list[tuple[str, np.ndarray, np.ndarray]],
    output_dir: str,
    filename: str,
    x_label: str,
    y_label: str,
    title: str,
) -> Path:
    if not payloads:
        raise RuntimeError("No split payloads provided for metric scatter plot.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig, axes = plt.subplots(1, len(payloads), figsize=(6.2 * len(payloads), 4.6), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    for ax, (split_name, values, difficulty) in zip(axes, payloads):
        mask = np.isfinite(values) & np.isfinite(difficulty)
        if np.count_nonzero(mask) < 3:
            raise RuntimeError(f"Need at least three finite samples to plot metric scatter for split '{split_name}'.")
        filtered_values = values[mask]
        filtered_diff = difficulty[mask]
        corr = float(np.corrcoef(filtered_diff, filtered_values)[0, 1])
        mean_val = float(np.mean(filtered_values))
        ax.scatter(filtered_diff, filtered_values, s=14, alpha=0.7, edgecolors="none")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.set_title(f"{split_name} | r={corr:.3f} | mean={mean_val:.4f}", fontsize=10)

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved metric scatter plot to {out_path}.")
    return out_path


def _compute_better_ratio_per_bucket(
    alignment: ChannelAlignment,
    delta_errors: np.ndarray,
    exp_a_label: str,
    exp_b_label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if delta_errors.shape[0] != alignment.difficulty.shape[0]:
        raise ValueError("Delta error length must match difficulty length for bucketing.")
    bins = np.arange(0.0, 1.01, 0.1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    ratios = np.zeros(bin_centers.shape, dtype=np.float32)
    counts = np.zeros(bin_centers.shape, dtype=np.int64)

    for idx in range(bin_centers.size):
        low, high = bins[idx], bins[idx + 1]
        mask = (alignment.difficulty >= low) & (alignment.difficulty < high)
        bucket_delta = delta_errors[mask]
        total = bucket_delta.size
        counts[idx] = total
        if total == 0:
            ratios[idx] = np.nan
            continue
        better_a = np.count_nonzero(bucket_delta > 0.0)
        ratios[idx] = better_a / total

    print("Bucket statistics (difficulty bins of width 0.1):")
    for center, ratio, total in zip(bin_centers, ratios, counts):
        if np.isnan(ratio):
            print(f"  difficulty≈{center:.1f}: no samples")
        else:
            print(
                f"  difficulty≈{center:.1f}: total={total} | {exp_a_label} better ratio={ratio * 100:.1f}% | {exp_b_label} better ratio={(1 - ratio) * 100:.1f}%"
            )

    return bin_centers, ratios


def _plot_ratio_curve_grid(
    payloads: list[tuple[str, np.ndarray, np.ndarray]],
    output_dir: str,
    filename: str,
    exp_a_label: str,
) -> Path:
    if not payloads:
        raise RuntimeError("No split payloads provided for ratio curve plot.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig, axes = plt.subplots(1, len(payloads), figsize=(6.2 * len(payloads), 4.0), sharey=True, sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    for ax, (split_name, centers, ratios) in zip(axes, payloads):
        mask = np.isfinite(ratios)
        if np.count_nonzero(mask) < 2:
            raise RuntimeError(f"Need at least two populated buckets to plot ratio curve for split '{split_name}'.")
        x = centers[mask]
        y = ratios[mask]
        ax.plot(x, y, marker="o", linewidth=2.0, label=f"{split_name}")
        ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0, label="50% baseline")
        ax.set_xlabel("Channel difficulty (bucket centers)")
        ax.set_ylabel(f"P({exp_a_label} better)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_title(f"{split_name} buckets", fontsize=10)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Better ratio vs difficulty buckets")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved ratio curve grid to {out_path}.")
    return out_path


def main() -> None:
    args = _parse_args()

    exp_a_label = args.exp_a_label or Path(args.exp_a_dir).name
    exp_b_label = args.exp_b_label or Path(args.exp_b_dir).name

    target_splits = ["test", "train"]

    split_data: dict[str, dict[str, Any]] = {}
    for split_name in target_splits:
        print(f"Processing split '{split_name}' ...")
        idx_a, err_a = _load_experiment_channel_errors(args.exp_a_dir, split_name, args.metric)
        idx_b, err_b = _load_experiment_channel_errors(args.exp_b_dir, split_name, args.metric)
        idx_a, err_a = _sort_indices_and_errors(idx_a, err_a)
        idx_b, err_b = _sort_indices_and_errors(idx_b, err_b)
        sample_indices = _ensure_matching_indices(idx_a, idx_b)
        alignment = _align_sample_channel_difficulty(
            sample_indices,
            err_a,
            err_b,
            args.difficulty_path,
        )
        delta = compare_models(primary_errors=alignment.err_a, baseline_errors=alignment.err_b)

        _summarize(f"Experiment A ({exp_a_label}) channel errors [{split_name}]", alignment.err_a)
        _summarize(f"Experiment B ({exp_b_label}) channel errors [{split_name}]", alignment.err_b)

        better_b = np.count_nonzero(delta < 0.0)
        better_a = np.count_nonzero(delta > 0.0)
        tied = np.count_nonzero(np.isclose(delta, 0.0))
        total = delta.size
        print(
            f"Delta stats (B - A, split={split_name}): total={total} | A better={better_a} | B better={better_b} | ties={tied} | "
            f"mean_delta={float(np.mean(delta)):.6f}"
        )

        centers, ratios = _compute_better_ratio_per_bucket(
            alignment=alignment,
            delta_errors=delta,
            exp_a_label=exp_a_label,
            exp_b_label=exp_b_label,
        )

        split_data[split_name] = {
            "alignment": alignment,
            "delta": delta,
            "centers": centers,
            "ratios": ratios,
        }

    available_splits = [split for split in target_splits if split in split_data]
    if len(available_splits) < 2:
        raise RuntimeError("Expected both 'test' and 'train' splits to be available.")

    base_plot = Path(args.plot_name)

    def _named_plot(suffix: str) -> str:
        stem = base_plot.stem
        return f"{stem}_{suffix}{base_plot.suffix}"

    delta_payloads = [
        (split.capitalize(), split_data[split]["delta"], split_data[split]["alignment"].difficulty)
        for split in available_splits
    ]
    _plot_split_delta_scatter(
        payloads=delta_payloads,
        output_dir=args.output_dir,
        filename=args.plot_name,
        x_label="Channel difficulty",
        y_label=f"Error difference ({exp_b_label} - {exp_a_label})",
        title=f"Channel error delta vs difficulty ({args.metric})",
        exp_a_label=exp_a_label,
        zero_annotation=(
            f"> 0: {exp_a_label} better (lower error)\n"
            f"< 0: {exp_b_label} better"
        ),
    )

    exp_a_payloads = [
        (split.capitalize(), split_data[split]["alignment"].err_a, split_data[split]["alignment"].difficulty)
        for split in available_splits
    ]
    _plot_split_metric_scatter(
        payloads=exp_a_payloads,
        output_dir=args.output_dir,
        filename=_named_plot("expA_error_vs_difficulty"),
        x_label="Channel difficulty",
        y_label=f"{exp_a_label} channel error ({args.metric})",
        title=f"{exp_a_label} channel error vs difficulty ({args.metric})",
    )

    exp_b_payloads = [
        (split.capitalize(), split_data[split]["alignment"].err_b, split_data[split]["alignment"].difficulty)
        for split in available_splits
    ]
    _plot_split_metric_scatter(
        payloads=exp_b_payloads,
        output_dir=args.output_dir,
        filename=_named_plot("expB_error_vs_difficulty"),
        x_label="Channel difficulty",
        y_label=f"{exp_b_label} channel error ({args.metric})",
        title=f"{exp_b_label} channel error vs difficulty ({args.metric})",
    )

    ratio_payloads = [
        (split.capitalize(), split_data[split]["centers"], split_data[split]["ratios"])
        for split in available_splits
    ]
    _plot_ratio_curve_grid(
        payloads=ratio_payloads,
        output_dir=args.output_dir,
        filename=_named_plot("better_ratio_vs_difficulty"),
        exp_a_label=exp_a_label,
    )


if __name__ == "__main__":
    main()
