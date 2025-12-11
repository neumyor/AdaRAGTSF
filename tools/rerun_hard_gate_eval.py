#!/usr/bin/env python3
"""Re-evaluate ConcatGateRA checkpoints with a new hard gate threshold."""

import argparse
import copy
import os
import sys
from types import SimpleNamespace
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


DEFAULT_THRESHOLDS = [round(i / 10, 2) for i in range(11)]


def _discover_experiments(root_dir: str, name_filter: Optional[str]) -> Iterator[Tuple[str, str, str]]:
    root_dir = os.path.abspath(root_dir)
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Logs root not found: {root_dir}")
    entries = sorted(os.listdir(root_dir))
    for name in entries:
        exp_dir = os.path.join(root_dir, name)
        if not os.path.isdir(exp_dir):
            continue
        if name_filter and name_filter not in name:
            continue
        ckpt_path = os.path.join(exp_dir, "checkpoints", "checkpoint.pth")
        if os.path.isfile(ckpt_path):
            yield name, exp_dir, ckpt_path


def _load_init_args(ckpt_path: str) -> SimpleNamespace:
    payload = torch.load(ckpt_path, map_location="cpu")
    init_args = payload.get("init_args")
    if not init_args:
        raise RuntimeError(f"Checkpoint missing init_args metadata: {ckpt_path}")
    return SimpleNamespace(**init_args)


def _ensure_defaults(args_ns: SimpleNamespace, exp_name: str, exp_dir: str) -> None:
    if not getattr(args_ns, "model_id", None):
        args_ns.model_id = exp_name
    if not getattr(args_ns, "des", None):
        args_ns.des = "concat_gate_retest"
    if not getattr(args_ns, "task_name", None):
        args_ns.task_name = "long_term_forecast"
    if not getattr(args_ns, "log_dir", None):
        args_ns.log_dir = exp_dir
    if not getattr(args_ns, "log_root", None):
        args_ns.log_root = os.path.dirname(exp_dir)
    if not getattr(args_ns, "features", None):
        args_ns.features = "M"
    if not getattr(args_ns, "extra_tag", None):
        args_ns.extra_tag = ""


def _apply_device_override(args_ns: SimpleNamespace, device_override: Optional[str]) -> None:
    if device_override:
        lowered = device_override.lower()
        if lowered == "cpu":
            args_ns.use_gpu = False
            args_ns.device = "cpu"
            args_ns.gpu = None
            args_ns.use_multi_gpu = False
        else:
            args_ns.use_gpu = True
            args_ns.device = device_override
            if lowered.startswith("cuda:"):
                try:
                    args_ns.gpu = int(device_override.split(":", 1)[1])
                except (ValueError, IndexError):
                    args_ns.gpu = 0
    else:
        use_gpu = bool(getattr(args_ns, "use_gpu", False)) and torch.cuda.is_available()
        args_ns.use_gpu = use_gpu
        if use_gpu:
            gpu_id = getattr(args_ns, "gpu", 0)
            args_ns.device = args_ns.device if getattr(args_ns, "device", None) else f"cuda:{gpu_id}"
        else:
            args_ns.device = "cpu"
            args_ns.use_multi_gpu = False


def _format_setting(args_ns: SimpleNamespace, suffix: str) -> str:
    return (
        "{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_{}".format(
            getattr(args_ns, "task_name", "long_term_forecast"),
            getattr(args_ns, "model_id", suffix),
            getattr(args_ns, "model", "ConcatGateRA"),
            getattr(args_ns, "data", "custom"),
            getattr(args_ns, "des", "concat_gate_retest"),
            getattr(args_ns, "features", "M"),
            getattr(args_ns, "seq_len", 96),
            getattr(args_ns, "label_len", 48),
            getattr(args_ns, "pred_len", 96),
            getattr(args_ns, "d_model", 16),
            getattr(args_ns, "n_heads", 2),
            getattr(args_ns, "e_layers", 2),
            getattr(args_ns, "d_layers", 1),
            getattr(args_ns, "d_ff", 32),
            getattr(args_ns, "expand", 2),
            getattr(args_ns, "d_conv", 4),
            getattr(args_ns, "factor", 1),
            getattr(args_ns, "embed", "timeF"),
            suffix,
        )
    )


def _load_test_metrics(log_dir: str) -> np.ndarray:
    metrics_path = os.path.join(log_dir, "results", "test_metrics.npy")
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Missing test metrics at {metrics_path}")
    return np.load(metrics_path)


def _print_table(exp_name: str, rows: List[Tuple[float, np.ndarray]]) -> None:
    if not rows:
        return
    header = "| Threshold | Test MSE | Test MAE | Test RMSE | Test MAPE | Test MSPE |"
    separator = "|----------|----------|----------|-----------|-----------|-----------|"
    print(f"\n[RESULTS] {exp_name}")
    print(header)
    print(separator)
    for thr, metrics in rows:
        mae, mse, rmse, mape, mspe = metrics
        print(
            f"| {thr:0.2f} | {mse:0.6f} | {mae:0.6f} | {rmse:0.6f} | {mape:0.6f} | {mspe:0.6f} |"
        )


def _override_gate_threshold(exp: Exp_Long_Term_Forecast, new_thr: float) -> None:
    backend = exp.model.module if hasattr(exp.model, "module") else exp.model
    if not hasattr(backend, "hard_gate_threshold"):
        raise AttributeError("Backend model does not expose hard_gate_threshold")
    backend.hard_gate_threshold = new_thr
    exp.args.hard_gate_threshold = new_thr


def _run_single(
    exp_name: str,
    exp_dir: str,
    ckpt_path: str,
    thresholds: List[float],
    device_override: Optional[str],
) -> None:
    ckpt_path = os.path.abspath(ckpt_path)
    base_args = _load_init_args(ckpt_path)
    rows: List[Tuple[float, np.ndarray]] = []

    for thr in thresholds:
        args_ns = copy.deepcopy(base_args)
        _ensure_defaults(args_ns, exp_name, exp_dir)
        args_ns.is_training = 0
        args_ns.eval_checkpoint = ckpt_path
        args_ns.init_checkpoint = ""
        args_ns.des = f"concat_gate_retest_thr_{thr:0.2f}"
        args_ns.log_dir = os.path.join(exp_dir, f"eval_hgt_{thr:0.2f}")
        os.makedirs(args_ns.log_dir, exist_ok=True)

        _apply_device_override(args_ns, device_override)

        exp = Exp_Long_Term_Forecast(args_ns)
        _override_gate_threshold(exp, thr)

        setting = _format_setting(args_ns, f"retest_{exp_name}_{thr:0.2f}")
        print(f"[INFO] Testing {exp_name} with hard_gate_threshold={thr:0.2f}")
        exp.test(setting, test=0)
        try:
            metrics = _load_test_metrics(args_ns.log_dir)
            rows.append((thr, metrics))
        except FileNotFoundError as exc:
            print(f"[WARN] Missing metrics for {exp_name} @ {thr:0.2f}: {exc}")

        torch.cuda.empty_cache()

    _print_table(exp_name, rows)


def main(cli_args: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Batch re-test ConcatGateRA checkpoints with a new hard gate threshold.")
    parser.add_argument(
        "--logs-root",
        type=str,
        default="/home/wangjing/RAFLib/logs/ConcatRA_HardGate_TrainRandomMask",
        help="Directory containing experiment subfolders with checkpoints",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="*",
        default=None,
        help="List of hard gate thresholds to evaluate (default: 0.0 to 1.0 step 0.1)",
    )
    parser.add_argument(
        "--name-filter",
        type=str,
        default=None,
        help="Optional substring to filter experiment folder names",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force device, e.g., 'cpu' or 'cuda:0'. Defaults to checkpoint setting",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of experiments to process",
    )
    args = parser.parse_args(cli_args)

    try:
        experiments = list(_discover_experiments(args.logs_root, args.name_filter))
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    if not experiments:
        print(f"[WARN] No checkpoints found under {args.logs_root}")
        return

    thresholds = args.thresholds if args.thresholds else DEFAULT_THRESHOLDS

    processed = 0
    for exp_name, exp_dir, ckpt_path in experiments:
        if args.limit is not None and processed >= args.limit:
            break
        try:
            _run_single(exp_name, exp_dir, ckpt_path, thresholds, args.device)
            processed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Failed to evaluate {exp_name}: {exc}")

    print(f"[INFO] Completed {processed} experiment(s)")


if __name__ == "__main__":
    main()
