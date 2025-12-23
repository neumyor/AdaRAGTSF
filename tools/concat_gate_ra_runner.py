#!/usr/bin/env python3
"""Evaluate ConcatGateRA checkpoints across multiple hard-gate thresholds without shelling out."""

from __future__ import annotations

import argparse
from argparse import BooleanOptionalAction
import os
from pathlib import Path
from typing import List
import sys
import os

PROJECT_ROOT = os.getcwd()
print(f"Project root: {PROJECT_ROOT}")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from run import _configure_device, _set_global_seed, build_arg_parser
import torch.nn as nn

RUN_ARG_PARSER = build_arg_parser(add_help=False)

EVAL_ARG_FIELDS: List[str] = [
    "task_name",
    "model_id",
    "data",
    "root_path",
    "data_path",
    "log_root",
    "channel_limit",
    "enc_in",
    "dec_in",
    "c_out",
    "seq_len",
    "label_len",
    "pred_len",
    "features",
    "topk",
    "kb_stride",
    "latent_dim",
    "phase_layers",
    "period_len",
    "phase_encoder_hidden",
    "predictor_hidden",
    "phase_num_routers",
    "phase_attn_heads",
    "batch_size",
    "learning_rate",
    "difficulty_mode",
    "concat_norm_mode",
    "difficulty_results_dir",
    "difficulty_file_suffix",
    "difficulty_dataset_label",
    "default_difficulty_value",
    "random_gate_prob",
    "num_workers",
    "seed",
]


def _format_threshold(value: float) -> str:
    raw = f"{value:.10g}"
    return raw.replace("-", "m").replace(".", "p")


def _ensure_checkpoint(exp_dir: Path) -> Path:
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    ckpt = exp_dir / "checkpoints" / "checkpoint.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    return ckpt.resolve()


def _append_arg(cli: List[str], name: str, value) -> None:
    if value is None:
        return
    literal = "True" if isinstance(value, bool) and value else "False" if isinstance(value, bool) else str(value)
    cli.extend([f"--{name}", literal])


def _build_run_args(base_args: argparse.Namespace, threshold: float, ckpt_path: Path, log_dir: Path, description: str):
    cli: List[str] = [
        "--is_training",
        "0",
        "--model",
        base_args.model,
        "--des",
        description,
        "--log_dir",
        str(log_dir),
        "--eval_checkpoint",
        str(ckpt_path),
        "--hard_gate_threshold",
        str(threshold),
    ]
    for field in EVAL_ARG_FIELDS:
        value = getattr(base_args, field, None)
        _append_arg(cli, field, value)
    run_args = RUN_ARG_PARSER.parse_args(cli)

    ckpt_abs = os.path.abspath(os.path.expanduser(run_args.eval_checkpoint))
    if not os.path.isfile(ckpt_abs):
        raise FileNotFoundError(f"Checkpoint file missing during evaluation: {ckpt_abs}")
    run_args.eval_checkpoint = ckpt_abs
    if not run_args.log_dir:
        candidate = os.path.dirname(ckpt_abs)
        if os.path.basename(candidate) == "checkpoints":
            candidate = os.path.dirname(candidate)
        run_args.log_dir = candidate

    return run_args


def _format_setting(args) -> str:
    ii = 0
    return "{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_{}".format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.des,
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
        ii,
    )


def _evaluate_threshold(base_args: argparse.Namespace, threshold: float, ckpt_path: Path, exp_dir: Path) -> None:
    tag = _format_threshold(threshold)
    description = base_args.eval_description_template.format(tag=tag, threshold=threshold)
    log_dir = exp_dir / f"eval_hardgate_{tag}"
    if base_args.dry_run:
        print(f"[DRY-RUN] Would evaluate threshold={threshold} -> log_dir={log_dir}")
        return
    log_dir.mkdir(parents=True, exist_ok=True)

    run_args = _build_run_args(base_args, threshold, ckpt_path, log_dir, description)
    _set_global_seed(run_args.seed)
    _configure_device(run_args)

    exp = Exp_Long_Term_Forecast(run_args)
    _override_gate_threshold(exp, threshold)
    
    setting = _format_setting(run_args)
    print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    exp.test(setting, test=0)


def _override_gate_threshold(exp: Exp_Long_Term_Forecast, threshold: float) -> None:
    model = getattr(exp, "model", None)
    if model is None:
        return
    backend = model.module if isinstance(model, nn.DataParallel) else model
    if hasattr(backend, "hard_gate_threshold"):
        backend.hard_gate_threshold = float(threshold)
        print(f"[GateOverride] Set hard_gate_threshold to {threshold}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ConcatGateRA checkpoints across thresholds")
    parser.add_argument("experiment_dir", help="Path to the finished experiment directory")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.0])
    parser.add_argument("--model", default="ConcatGateRA")
    parser.add_argument("--task_name", default="long_term_forecast")
    parser.add_argument("--model_id", default="eval_runner")
    parser.add_argument("--eval_description_template", default="weather_eval_hardgate_{tag}")
    parser.add_argument("--data", default="custom")
    parser.add_argument("--root_path", default="./data/weather/")
    parser.add_argument("--data_path", default="weather.csv")
    parser.add_argument("--log_root", default="./logs")
    parser.add_argument("--channel_limit", type=int, default=21)
    parser.add_argument("--enc_in", type=int, default=21)
    parser.add_argument("--dec_in", type=int, default=21)
    parser.add_argument("--c_out", type=int, default=21)
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--features", default="M")
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--kb_stride", type=int, default=4)
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--phase_layers", type=int, default=2)
    parser.add_argument("--period_len", type=int, default=24)
    parser.add_argument("--phase_encoder_hidden", type=int, default=16)
    parser.add_argument("--predictor_hidden", type=int, default=32)
    parser.add_argument("--phase_num_routers", type=int, default=4)
    parser.add_argument("--phase_attn_heads", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--difficulty_mode", default="difficulty-hard-gate")
    parser.add_argument("--concat_norm_mode", default="local_revin")
    parser.add_argument("--difficulty_results_dir", default="logs/difficulty")
    parser.add_argument("--difficulty_file_suffix", default="phaseformer_difficulty")
    parser.add_argument("--difficulty_dataset_label", default="Weather")
    parser.add_argument("--default_difficulty_value", type=float, default=0.0)
    parser.add_argument("--random_gate_prob", type=float, default=0.25)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry_run", action=BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = Path(args.experiment_dir).expanduser().resolve()
    checkpoint_path = _ensure_checkpoint(exp_dir)

    for threshold in args.thresholds:
        _evaluate_threshold(args, threshold, checkpoint_path, exp_dir)


if __name__ == "__main__":
    main()
