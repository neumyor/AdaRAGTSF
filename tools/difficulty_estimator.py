#!/usr/bin/env python3
"""Estimate per-sample difficulty from a trained backbone model.

This tool runs inference on dataset splits, computes sample-level prediction errors,
normalizes them to [0, 1], and exports difficulty files compatible with existing
project conventions (``*_error_difficulty.npy`` and optional channel-level NPZ).

Typical usage:
    python tools/difficulty_estimator.py \
        --config configs/weather_patchtst_192_96.yaml \
        --checkpoint outputs/.../checkpoints/checkpoint.pth \
        --dataset weather \
        --output-dir outputs/difficulty/weather_patchtst_192_96 \
        --metric mae \
        --high-quantile 0.8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider
from exp.exp_basic import MODEL_REGISTRY
from exp.exp_long_term_forecasting import RETRIEVAL_MODELS
from run import _configure_device, _load_args_from_yaml
from tools.difficulty_utils import min_max_normalize
from tools.error_metrics_utils import compute_sample_channel_errors

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate sample difficulty from model prediction errors.")
    parser.add_argument("--config", required=True, type=str, help="YAML config consumed by run.py")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Backbone checkpoint path")
    parser.add_argument("--dataset", default=None, type=str, help="Dataset tag for output files")
    parser.add_argument("--output-dir", default="outputs/difficulty", type=Path, help="Output directory")
    parser.add_argument("--metric", choices=["mae", "mse"], default="mae", help="Error metric")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS), help="Splits to process")
    parser.add_argument(
        "--high-quantile",
        type=float,
        default=0.8,
        help="Difficulty quantile used to mark high-difficulty samples (default: 0.8)",
    )
    parser.add_argument(
        "--high-threshold",
        type=float,
        default=None,
        help="Optional fixed threshold in [0,1]; if set, overrides --high-quantile",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override, e.g. cpu or cuda:0")
    parser.add_argument("--batch-limit", type=int, default=None, help="Optional debug cap per split")
    return parser.parse_args()


def _load_model_from_checkpoint(args: argparse.Namespace, checkpoint: Path) -> torch.nn.Module:
    model_name = getattr(args, "model", None)
    if not model_name or model_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_REGISTRY.keys())}")

    model = MODEL_REGISTRY[model_name].Model(args).float().to(args.device)
    payload = torch.load(str(checkpoint), map_location=args.device)
    state_dict = payload.get("state_dict") if isinstance(payload, dict) else payload
    if state_dict is None:
        raise RuntimeError(f"Checkpoint at {checkpoint} does not contain state_dict")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _prepare_retrieval_cache_if_needed(model: torch.nn.Module, args: argparse.Namespace) -> None:
    if not hasattr(model, "prepare_dataset"):
        return
    train_set, _ = data_provider(args, flag="train")
    val_set, _ = data_provider(args, flag="val")
    test_set, _ = data_provider(args, flag="test")
    model.prepare_dataset(train_set, val_set, test_set)


def _forward_once(
    model: torch.nn.Module,
    args: argparse.Namespace,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    batch_x_mark: torch.Tensor,
    batch_y_mark: torch.Tensor,
    index,
    split: str,
) -> torch.Tensor:
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
    dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_inp], dim=1)

    if args.model in RETRIEVAL_MODELS:
        outputs = model(batch_x, index, mode="valid" if split == "val" else split)
    else:
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    return outputs[:, -args.pred_len :, :]


def _collect_predictions(
    model: torch.nn.Module,
    args: argparse.Namespace,
    split: str,
    batch_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, loader = data_provider(args, flag=split)
    pred_chunks = []
    true_chunks = []
    index_chunks = []
    fallback_cursor = 0

    with torch.no_grad():
        for batch_idx, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(
            enumerate(loader),
            total=len(loader),
            desc=f"difficulty_estimator/{split}",
        ):
            if batch_limit is not None and batch_idx >= batch_limit:
                break

            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            batch_x_mark = batch_x_mark.float().to(args.device)
            batch_y_mark = batch_y_mark.float().to(args.device)

            outputs = _forward_once(model, args, batch_x, batch_y, batch_x_mark, batch_y_mark, index, split)
            f_dim = -1 if args.features == "MS" else 0
            pred = outputs[:, :, f_dim:].detach().cpu().numpy().astype(np.float32, copy=False)
            true = batch_y[:, -args.pred_len :, f_dim:].detach().cpu().numpy().astype(np.float32, copy=False)

            if index is None:
                bs = pred.shape[0]
                idx = np.arange(fallback_cursor, fallback_cursor + bs, dtype=np.int64)
                fallback_cursor += bs
            elif torch.is_tensor(index):
                idx = index.detach().cpu().numpy().astype(np.int64, copy=False)
            else:
                idx = np.asarray(index, dtype=np.int64)

            pred_chunks.append(pred)
            true_chunks.append(true)
            index_chunks.append(idx)

    if not pred_chunks:
        return (
            np.empty((0, args.pred_len, 0), dtype=np.float32),
            np.empty((0, args.pred_len, 0), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.concatenate(pred_chunks, axis=0),
        np.concatenate(true_chunks, axis=0),
        np.concatenate(index_chunks, axis=0),
    )


def _save_outputs(
    output_dir: Path,
    dataset: str,
    split: str,
    indices: np.ndarray,
    per_sample_difficulty: np.ndarray,
    channel_difficulty: np.ndarray,
    hard_threshold: float,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    idx_col = indices.astype(np.int64, copy=False).reshape(-1, 1)
    diff_col = per_sample_difficulty.reshape(-1, 1).astype(np.float32, copy=False)
    difficulty_payload = np.concatenate([idx_col, diff_col], axis=1)

    primary = output_dir / f"{dataset}_{split}_error_difficulty.npy"
    np.save(primary, difficulty_payload)

    channel_file = output_dir / f"{dataset}_{split}_error_channel_difficulty.npz"
    np.savez(
        channel_file,
        indices=indices.astype(np.int64, copy=False),
        channel_difficulty=channel_difficulty.astype(np.float32, copy=False),
    )

    hard_mask = (per_sample_difficulty >= hard_threshold).astype(np.int64)
    hard_file = output_dir / f"{dataset}_{split}_hard_mask.npy"
    np.save(hard_file, np.stack([indices.astype(np.int64, copy=False), hard_mask], axis=1))

    return {
        "difficulty": str(primary),
        "channel_difficulty": str(channel_file),
        "hard_mask": str(hard_file),
    }


def main() -> None:
    cli = parse_args()
    ckpt = cli.checkpoint.expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    if cli.high_threshold is not None and not (0.0 <= cli.high_threshold <= 1.0):
        raise ValueError("--high-threshold must be in [0, 1]")
    if not (0.0 < cli.high_quantile < 1.0):
        raise ValueError("--high-quantile must be in (0, 1)")

    args = _load_args_from_yaml(cli.config)
    if cli.device is not None:
        args.device = str(cli.device)
        args.use_gpu = str(cli.device).startswith("cuda")
        args.gpu = int(str(args.device).split(":")[-1]) if args.use_gpu and ":" in str(args.device) else 0
    else:
        _configure_device(args)

    model = _load_model_from_checkpoint(args, ckpt)
    _prepare_retrieval_cache_if_needed(model, args)

    dataset_name = cli.dataset or str(getattr(args, "data", "dataset"))
    out_dir = cli.output_dir.expanduser().resolve()

    summary: Dict[str, Dict[str, object]] = {}
    for split in cli.splits:
        pred, true, indices = _collect_predictions(model, args, split, cli.batch_limit)
        if pred.shape != true.shape:
            raise RuntimeError(f"{split}: prediction shape {pred.shape} != target shape {true.shape}")
        if pred.shape[0] != indices.shape[0]:
            raise RuntimeError(f"{split}: sample count mismatch between predictions and indices")

        channel_errors = compute_sample_channel_errors(pred, true, metric=cli.metric)
        channel_difficulty = min_max_normalize(channel_errors)
        sample_difficulty = channel_difficulty.mean(axis=1).astype(np.float32, copy=False)

        hard_threshold = (
            float(cli.high_threshold)
            if cli.high_threshold is not None
            else float(np.quantile(sample_difficulty, cli.high_quantile))
        )

        paths = _save_outputs(
            out_dir,
            dataset_name,
            split,
            indices,
            sample_difficulty,
            channel_difficulty,
            hard_threshold,
        )

        hard_ratio = float((sample_difficulty >= hard_threshold).mean()) if sample_difficulty.size else 0.0
        summary[split] = {
            "num_samples": int(sample_difficulty.shape[0]),
            "difficulty_min": float(sample_difficulty.min()) if sample_difficulty.size else 0.0,
            "difficulty_max": float(sample_difficulty.max()) if sample_difficulty.size else 0.0,
            "difficulty_mean": float(sample_difficulty.mean()) if sample_difficulty.size else 0.0,
            "hard_threshold": hard_threshold,
            "hard_ratio": hard_ratio,
            **paths,
        }

    summary_file = out_dir / f"{dataset_name}_difficulty_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Difficulty estimation completed for dataset={dataset_name}")
    print(f"Summary: {summary_file}")
    for split, stats in summary.items():
        print(
            f"  [{split}] n={stats['num_samples']}, hard_threshold={stats['hard_threshold']:.4f}, "
            f"hard_ratio={stats['hard_ratio']:.3f}, file={stats['difficulty']}"
        )


if __name__ == "__main__":
    main()
