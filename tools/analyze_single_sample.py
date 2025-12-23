#!/usr/bin/env python3
"""Inspect one dataset index across two experiment folders."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(REPO_ROOT))

from tools.sample_level_model_compare import (  # noqa: E402
    _align_samples,
    _build_dataset_args,
    _build_lookup,
    _extract_feature,
    _fetch_input_sequence,
    _load_experiment_outputs,
    _mae_per_sample,
    _mse_per_sample,
    _normalize_split_name,
)
from data_provider.data_factory import data_provider  # noqa: E402


def _per_feature_stats(pred: np.ndarray, true: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-feature mse/mae/bias arrays averaged over the horizon."""
    diff = pred - true
    mse = np.mean(diff ** 2, axis=0)
    mae = np.mean(np.abs(diff), axis=0)
    bias = np.mean(diff, axis=0)
    return {"mse": mse, "mae": mae, "bias": bias}


def _per_horizon_stats(pred: np.ndarray, true: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-horizon mse/mae arrays aggregated across features."""
    diff = pred - true
    mse = np.mean(diff ** 2, axis=1)
    mae = np.mean(np.abs(diff), axis=1)
    return {"mse": mse, "mae": mae}


def _format_ranked(values: np.ndarray, label: str, top_k: int = 5) -> str:
    order = np.argsort(values)[::-1]
    lines = [label]
    for rank in range(min(top_k, len(order))):
        idx = int(order[rank])
        lines.append(f"  #{rank + 1:02d} -> dim {idx:02d}: {values[idx]:.6f}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep-dive into a single dataset index.")
    parser.add_argument("--sample_idx", type=int, required=True, help="Dataset index to analyze.")
    parser.add_argument("--split", type=str, required=True, choices=["train", "val", "test"], help="Dataset split used when exporting npy files.")
    parser.add_argument("--exp_a", type=str, required=True, help="Experiment directory for model A.")
    parser.add_argument("--exp_b", type=str, required=True, help="Experiment directory for model B.")
    parser.add_argument("--model_a_name", type=str, default="Model A")
    parser.add_argument("--model_b_name", type=str, default="Model B")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--features", type=str, default="M")
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--seq_len", type=int, default=336)
    parser.add_argument("--label_len", type=int, default=168)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--channel_limit", type=int, default=-1)
    parser.add_argument("--augmentation_ratio", type=float, default=0.0)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--plot_feature_index", type=int, default=-1, help="Feature index for optional inspection signal.")
    parser.add_argument("--dump_json", type=str, default="", help="Optional JSON path to store stats.")
    parser.add_argument("--save_plot", type=str, default="", help="Optional path to save the overlay figure.")
    return parser.parse_args()


def _locate_sample(shared_indices: np.ndarray, sample_idx: int) -> int:
    matches = np.where(shared_indices == sample_idx)[0]
    if matches.size == 0:
        raise SystemExit(f"Sample idx {sample_idx} not present in both experiments.")
    return int(matches[0])


def analyze_sample(args: argparse.Namespace) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    split = _normalize_split_name(args.split)
    dataset_args = _build_dataset_args(args)
    dataset, _ = data_provider(dataset_args, flag=split)

    preds_a, trues_a, idx_a = _load_experiment_outputs(args.exp_a, split)
    preds_b, trues_b, idx_b = _load_experiment_outputs(args.exp_b, split)

    lookup_a = _build_lookup(preds_a, trues_a, idx_a)
    lookup_b = _build_lookup(preds_b, trues_b, idx_b)

    shared_indices, aligned_a, aligned_b, aligned_true = _align_samples(lookup_a, lookup_b)
    shared_indices = np.asarray(shared_indices)
    pos = _locate_sample(shared_indices, args.sample_idx)

    sample_a = aligned_a[pos]
    sample_b = aligned_b[pos]
    sample_true = aligned_true[pos]

    overall = {
        "mse_a": float(_mse_per_sample(sample_a[None, ...], sample_true[None, ...])[0]),
        "mse_b": float(_mse_per_sample(sample_b[None, ...], sample_true[None, ...])[0]),
        "mae_a": float(_mae_per_sample(sample_a[None, ...], sample_true[None, ...])[0]),
        "mae_b": float(_mae_per_sample(sample_b[None, ...], sample_true[None, ...])[0]),
    }
    overall["delta_mse"] = overall["mse_a"] - overall["mse_b"]
    overall["delta_mae"] = overall["mae_a"] - overall["mae_b"]

    per_feature_a = _per_feature_stats(sample_a, sample_true)
    per_feature_b = _per_feature_stats(sample_b, sample_true)
    feature_delta = per_feature_a["mse"] - per_feature_b["mse"]

    per_horizon_a = _per_horizon_stats(sample_a, sample_true)
    per_horizon_b = _per_horizon_stats(sample_b, sample_true)
    horizon_delta = per_horizon_a["mse"] - per_horizon_b["mse"]

    input_series = _fetch_input_sequence(dataset, args.sample_idx, args.plot_feature_index)
    target_series = _extract_feature(sample_true, args.plot_feature_index)
    pred_series_a = _extract_feature(sample_a, args.plot_feature_index)
    pred_series_b = _extract_feature(sample_b, args.plot_feature_index)

    arrays = {
        "per_feature_mse_a": per_feature_a["mse"],
        "per_feature_mse_b": per_feature_b["mse"],
        "per_feature_mae_a": per_feature_a["mae"],
        "per_feature_mae_b": per_feature_b["mae"],
        "per_feature_bias_a": per_feature_a["bias"],
        "per_feature_bias_b": per_feature_b["bias"],
        "feature_delta": feature_delta,
        "per_horizon_mse_a": per_horizon_a["mse"],
        "per_horizon_mse_b": per_horizon_b["mse"],
        "horizon_delta": horizon_delta,
        "input_series": input_series,
        "target_series": target_series,
        "pred_series_a": pred_series_a,
        "pred_series_b": pred_series_b,
    }
    return overall, arrays


def maybe_dump_json(path: str, overall: Dict[str, float], arrays: Dict[str, np.ndarray]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"overall": overall}
    payload.update({k: v.tolist() for k, v in arrays.items()})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def maybe_plot(path: str, args: argparse.Namespace, arrays: Dict[str, np.ndarray]) -> None:
    if not path:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa

    steps = np.arange(len(arrays["target_series"]))
    plt.figure(figsize=(10, 4))
    plt.plot(steps, arrays["target_series"], label="Ground Truth", color="black")
    plt.plot(steps, arrays["pred_series_a"], label=args.model_a_name, color="green")
    plt.plot(steps, arrays["pred_series_b"], label=args.model_b_name, color="red")
    plt.xlabel("Forecast horizon")
    plt.ylabel("Value")
    plt.title(f"Idx {args.sample_idx} comparison")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    overall, arrays = analyze_sample(args)

    header = f"Sample {args.sample_idx} ({args.split}) | {args.model_a_name} vs {args.model_b_name}"
    print("=" * len(header))
    print(header)
    print("=" * len(header))
    print(f"Overall MSE -> {args.model_a_name}: {overall['mse_a']:.6f}, {args.model_b_name}: {overall['mse_b']:.6f}")
    print(f"Overall MAE -> {args.model_a_name}: {overall['mae_a']:.6f}, {args.model_b_name}: {overall['mae_b']:.6f}")
    print(f"ΔMSE (A-B): {overall['delta_mse']:.6f}")
    print(f"ΔMAE (A-B): {overall['delta_mae']:.6f}")

    print(_format_ranked(np.abs(arrays["feature_delta"]), "Largest feature-wise ΔMSE"))
    print(_format_ranked(np.abs(arrays["horizon_delta"]), "Largest horizon-wise ΔMSE"))

    top_feature = int(np.argmax(np.abs(arrays["feature_delta"])))
    print(f"Most divergent feature: dim {top_feature} | MSE_A={arrays['per_feature_mse_a'][top_feature]:.6f}, MSE_B={arrays['per_feature_mse_b'][top_feature]:.6f}")

    maybe_dump_json(args.dump_json, overall, arrays)
    maybe_plot(args.save_plot, args, arrays)


if __name__ == "__main__":
    main()
