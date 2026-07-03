#!/usr/bin/env python3
"""Generate error-based difficulty files by loading model/backbone from run.py YAML config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from exp.exp_basic import MODEL_REGISTRY
from exp.exp_long_term_forecasting import RETRIEVAL_MODELS
from run import _configure_device, _load_args_from_yaml
from tools.difficulty_utils import min_max_normalize
from tools.error_metrics_utils import compute_sample_channel_errors

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-channel/per-sample error difficulty from YAML + checkpoint."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to YAML config file (same format consumed by run.py).",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Checkpoint path used to load trained weights.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset label used for output naming; defaults to YAML args.data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/difficulty"),
        help="Directory to store generated difficulty files (default: outputs/difficulty).",
    )
    parser.add_argument(
        "--metric",
        choices=["mae", "mse"],
        default="mae",
        help="Per-sample channel error metric before normalization (default: mae).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Dataset splits to process (default: train val test).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional override device, e.g. cpu or cuda:0.",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=None,
        help="Optional cap on processed batches per split for debugging.",
    )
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
            desc=f"difficulty/{split}",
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

    pred_all = np.concatenate(pred_chunks, axis=0)
    true_all = np.concatenate(true_chunks, axis=0)
    idx_all = np.concatenate(index_chunks, axis=0)
    return pred_all, true_all, idx_all


def _summarize_per_sample(channel_scores: np.ndarray) -> np.ndarray:
    if channel_scores.ndim != 2:
        raise ValueError("Channel difficulty tensor must be 2-D for per-sample summary.")
    return channel_scores.mean(axis=1).astype(np.float32, copy=False)


def _save_difficulty(
    output_dir: Path,
    dataset: str,
    split: str,
    indices: np.ndarray,
    per_sample_difficulty: np.ndarray,
    channel_difficulty: np.ndarray,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    idx = indices.astype(np.int64, copy=False).reshape(-1, 1)
    payload = np.concatenate([idx, per_sample_difficulty.reshape(-1, 1)], axis=1)

    primary = output_dir / f"{dataset}_{split}_error_difficulty.npy"
    np.save(primary, payload)

    channel_payload = output_dir / f"{dataset}_{split}_error_channel_difficulty.npz"
    np.savez(
        channel_payload,
        indices=indices.astype(np.int64, copy=False),
        channel_difficulty=channel_difficulty.astype(np.float32, copy=False),
    )
    return primary, channel_payload


def main() -> None:
    cli = parse_args()
    ckpt_path = cli.checkpoint.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    args = _load_args_from_yaml(cli.config)

    if cli.device is not None:
        args.device = str(cli.device)
        args.use_gpu = str(cli.device).startswith("cuda")
        if args.use_gpu and ":" in args.device:
            args.gpu = int(str(args.device).split(":")[-1])
        else:
            args.gpu = 0
    else:
        _configure_device(args)

    model = _load_model_from_checkpoint(args, ckpt_path)
    _prepare_retrieval_cache_if_needed(model, args)

    dataset_name = cli.dataset or str(getattr(args, "data", "dataset"))
    output_dir = cli.output_dir.expanduser().resolve()

    summary: Dict[str, Dict[str, object]] = {}
    for split in cli.splits:
        pred, true, indices = _collect_predictions(model, args, split, cli.batch_limit)
        if pred.shape != true.shape:
            raise RuntimeError(f"{split}: pred shape {pred.shape} != true shape {true.shape}")
        if pred.shape[0] != indices.shape[0]:
            raise RuntimeError(f"{split}: sample count mismatch {pred.shape[0]} vs indices {indices.shape[0]}")

        channel_errors = compute_sample_channel_errors(pred, true, cli.metric)
        channel_difficulty = min_max_normalize(channel_errors)
        difficulty = _summarize_per_sample(channel_difficulty)
        primary_path, channel_path = _save_difficulty(
            output_dir, dataset_name, split, indices, difficulty, channel_difficulty
        )
        summary[split] = {
            "channel_min": float(channel_difficulty.min()) if channel_difficulty.size else 0.0,
            "channel_max": float(channel_difficulty.max()) if channel_difficulty.size else 0.0,
            "sample_min": float(difficulty.min()) if difficulty.size else 0.0,
            "sample_max": float(difficulty.max()) if difficulty.size else 0.0,
            "file": str(primary_path),
            "channel_file": str(channel_path),
        }

    print("Difficulty files generated:")
    for split, stats in summary.items():
        print(
            f"  {split}: channel difficulty[{stats['channel_min']:.3f}, {stats['channel_max']:.3f}] "
            f"sample difficulty[{stats['sample_min']:.3f}, {stats['sample_max']:.3f}]"
        )
        print(f"       summary file -> {stats['file']}")
        print(f"       channel file -> {stats['channel_file']}")


if __name__ == "__main__":
    main()
