#!/usr/bin/env python3
"""Utility to evaluate two checkpoints (retrieval vs PhaseFormer) and compare sample-wise errors."""

import argparse
import copy
import json
import os
import random
from typing import Dict

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from run import build_arg_parser, _configure_device

METRIC_KEYS = ["mae", "mse", "rmse", "mape", "mspe"]


def _compose_setting(args, run_index: int = 0) -> str:
    return "{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_{}_{}".format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.expand,
        args.d_conv,
        args.factor,
        args.embed,
        args.des,
        run_index,
    )


def _ensure_log_dir(args, ckpt_path: str) -> str:
    """Derive a log directory from checkpoint path when the user didn't pass one."""
    if getattr(args, "log_dir", ""):
        return args.log_dir
    candidate_dir = os.path.dirname(ckpt_path)
    if os.path.basename(candidate_dir) == "checkpoints":
        candidate_dir = os.path.dirname(candidate_dir)
    args.log_dir = candidate_dir
    return args.log_dir


def _load_state_dict(ckpt_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    loaded_obj = torch.load(ckpt_path, map_location=device)
    if isinstance(loaded_obj, dict) and "state_dict" in loaded_obj:
        return loaded_obj["state_dict"]
    return loaded_obj


def _metric_array_to_dict(metric_array: np.ndarray) -> Dict[str, float]:
    metric_array = metric_array.tolist()
    return {k: float(metric_array[idx]) for idx, k in enumerate(METRIC_KEYS)}


def _evaluate_single_checkpoint(
    base_args,
    ckpt_path: str,
    model_name: str,
    tag: str,
):
    args = copy.deepcopy(base_args)
    args.model = model_name
    args.is_training = 0
    args.eval_checkpoint = ckpt_path
    args.model_id = f"{base_args.model_id}_{tag}"
    args.des = f"{base_args.des}_{tag}"

    ckpt_path = os.path.abspath(os.path.expanduser(ckpt_path))
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"Checkpoint file not found: {ckpt_path}")

    log_dir = _ensure_log_dir(args, ckpt_path)
    setting = _compose_setting(args)
    exp_dir = log_dir if log_dir else os.path.join(args.log_root, setting)

    exp = Exp_Long_Term_Forecast(args)
    state_dict = _load_state_dict(ckpt_path, args.device)
    exp.model.load_state_dict(state_dict)

    print(f"Running test for {tag} ({model_name}) with setting {setting}")
    exp.test(setting, test=0)

    results_dir = os.path.join(exp_dir, "results")
    if not os.path.isdir(results_dir):
        raise SystemExit(f"Expected results directory not found: {results_dir}")

    test_pred = np.load(os.path.join(results_dir, "test_pred.npy"))
    test_true = np.load(os.path.join(results_dir, "test_true.npy"))
    test_metrics = np.load(os.path.join(results_dir, "test_metrics.npy"))
    val_metrics = np.load(os.path.join(results_dir, "val_metrics.npy"))

    indices_path = os.path.join(results_dir, "test_indices.npy")
    if os.path.exists(indices_path):
        test_indices = np.load(indices_path)
    else:
        print(f"Warning: {indices_path} missing, falling back to range indices")
        test_indices = np.arange(test_pred.shape[0])

    neighbor_hist_path = os.path.join(results_dir, "test_neighbor_hist.npy")
    neighbor_fut_path = os.path.join(results_dir, "test_neighbor_fut.npy")

    per_sample_mse = np.mean((test_pred - test_true) ** 2, axis=(1, 2))

    summary = {
        "tag": tag,
        "model": model_name,
        "setting": setting,
        "exp_dir": exp_dir,
        "results_dir": results_dir,
        "per_sample_mse": per_sample_mse,
        "test_indices": test_indices,
        "test_metrics": _metric_array_to_dict(test_metrics),
        "val_metrics": _metric_array_to_dict(val_metrics),
        "neighbor_hist_path": neighbor_hist_path if os.path.exists(neighbor_hist_path) else None,
        "neighbor_fut_path": neighbor_fut_path if os.path.exists(neighbor_fut_path) else None,
    }
    return summary


def _compare_models(
    concat_summary,
    phase_summary,
    topk: int,
):
    concat_mse = concat_summary["per_sample_mse"]
    phase_mse = phase_summary["per_sample_mse"]
    sample_count = min(len(concat_mse), len(phase_mse))
    concat_mse = concat_mse[:sample_count]
    phase_mse = phase_mse[:sample_count]

    concat_indices = concat_summary["test_indices"][:sample_count]
    phase_indices = phase_summary["test_indices"][:sample_count]
    if not np.array_equal(concat_indices, phase_indices):
        print("Warning: mismatch in sample indices between models; comparison uses positional order only")
        sample_ids = np.arange(sample_count)
    else:
        sample_ids = concat_indices

    improvements = concat_mse - phase_mse
    phase_better_mask = improvements > 0
    concat_better_mask = improvements < 0

    phase_better_indices = np.where(phase_better_mask)[0]
    concat_better_indices = np.where(concat_better_mask)[0]

    sorted_phase_idx = phase_better_indices[np.argsort(-improvements[phase_better_indices])]
    topk = min(topk, len(sorted_phase_idx))
    top_samples = []
    for rank, idx in enumerate(sorted_phase_idx[:topk], start=1):
        top_samples.append(
            {
                "rank": rank,
                "sample_id": int(sample_ids[idx]),
                "phase_mse": float(phase_mse[idx]),
                "concat_mse": float(concat_mse[idx]),
                "mse_gain": float(improvements[idx]),
            }
        )

    comparison = {
        "total_samples": int(sample_count),
        "phase_better_count": int(len(phase_better_indices)),
        "concat_better_count": int(len(concat_better_indices)),
        "phase_better_ratio": float(len(phase_better_indices) / sample_count),
        "concat_better_ratio": float(len(concat_better_indices) / sample_count),
        "mean_phase_mse": float(np.mean(phase_mse)),
        "mean_concat_mse": float(np.mean(concat_mse)),
        "top_phase_samples": top_samples,
    }
    return comparison


def _dump_report(report_path: str, concat_summary, phase_summary, comparison):
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)

    def _strip_large_arrays(entry):
        entry = dict(entry)
        entry.pop("per_sample_mse", None)
        entry.pop("test_indices", None)
        return entry

    payload = {
        "concat_model": _strip_large_arrays(concat_summary),
        "phase_model": _strip_large_arrays(phase_summary),
        "comparison": comparison,
    }
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"Comparison summary written to {report_path}")


def build_compare_parser():
    parent_parser = build_arg_parser(add_help=False)
    parser = argparse.ArgumentParser(
        description="Evaluate two checkpoints with identical data args and compare sample-wise errors",
        parents=[parent_parser],
    )
    parser.add_argument(
        "--concat_ckpt",
        type=str,
        required=True,
        help="Checkpoint path for the retrieval-augmented model",
    )
    parser.add_argument(
        "--phase_ckpt",
        type=str,
        required=True,
        help="Checkpoint path for the PhaseFormer (non-retrieval) model",
    )
    parser.add_argument(
        "--concat_model",
        type=str,
        default="ConcatRetrievalRA",
        help="Model name registered in Exp for the retrieval checkpoint",
    )
    parser.add_argument(
        "--phase_model",
        type=str,
        default="PhaseFormer",
        help="Model name registered in Exp for the PhaseFormer checkpoint",
    )
    parser.add_argument(
        "--report_path",
        type=str,
        default="./test_results/compare_summary.json",
        help="Where to store the JSON summary",
    )
    parser.add_argument(
        "--topk_samples",
        type=int,
        default=10,
        help="Number of sample IDs to list where PhaseFormer beats the retrieval model",
    )
    return parser


def main():
    parser = build_compare_parser()
    args = parser.parse_args()

    # Reuse the same seeding policy from run.py for reproducibility
    seed = getattr(args, "seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    _configure_device(args)

    concat_summary = _evaluate_single_checkpoint(
        args,
        args.concat_ckpt,
        args.concat_model,
        tag="concat",
    )
    phase_summary = _evaluate_single_checkpoint(
        args,
        args.phase_ckpt,
        args.phase_model,
        tag="phase",
    )

    comparison = _compare_models(concat_summary, phase_summary, args.topk_samples)
    _dump_report(args.report_path, concat_summary, phase_summary, comparison)


if __name__ == "__main__":
    main()
