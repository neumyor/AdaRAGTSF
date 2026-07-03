#!/usr/bin/env python3
"""Export Monte Carlo Dropout variance difficulty files for saved experiments."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from data_provider.data_factory import data_provider
from exp.exp_long_term_forecasting import RETRIEVAL_MODELS
from tools.difficulty_utils import min_max_normalize
from tools.experiment_loader import load_model_from_experiment

SPLITS = ("test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-channel MC-dropout difficulty scores normalized into [0, 1]."
    )
    parser.add_argument(
        "--experiment_path",
        required=True,
        help="Experiment directory (or checkpoint path) under outputs/.",
    )
    parser.add_argument(
        "--ckpt_filename",
        default="checkpoint.pth",
        help="Checkpoint file name inside the experiment directory (default: checkpoint.pth).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of stochastic forward passes per input sample (default: 20).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device used for inference, e.g. cpu or cuda:0 (default: cpu).",
    )
    parser.add_argument(
        "--batch_limit",
        type=int,
        default=None,
        help="Optional cap on processed batches for debugging.",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset label used for the difficulty file naming convention.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/difficulty"),
        help="Directory to store generated difficulty files (default: outputs/difficulty).",
    )
    return parser.parse_args()


def _update_device_flags(args: argparse.Namespace, device: torch.device) -> None:
    """Mirror utility from experiment scripts to keep args consistent."""

    use_gpu = device.type == "cuda"
    args.device = str(device)
    args.use_gpu = use_gpu
    args.gpu = device.index or 0 if use_gpu else None


def _prepare_loader(args: argparse.Namespace, split: str):
    dataset, loader = data_provider(args, flag=split)
    print(
        f"[debug] Loaded {split} dataset from {getattr(args, 'root_path', 'N/A')}/"
        f"{getattr(args, 'data_path', 'N/A')} with {len(dataset)} samples."
    )
    return dataset, loader


def _forward_pass(
    model: nn.Module,
    args: argparse.Namespace,
    batch_x: torch.Tensor,
    batch_x_mark: torch.Tensor,
    batch_y: torch.Tensor,
    batch_y_mark: torch.Tensor,
    index,
) -> torch.Tensor:
    """Single stochastic forward pass keeping dropout active."""

    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
    dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_inp], dim=1)

    if args.model in RETRIEVAL_MODELS:
        outputs = model(batch_x, index, mode="test")
    else:
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    return outputs[:, -args.pred_len :, :]


def _collect_channel_variances(
    model: nn.Module,
    args: argparse.Namespace,
    loader,
    k_samples: int,
    batch_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-sample per-channel predictive variance under MC Dropout."""

    print(
        f"[debug] Starting MC variance collection with K={k_samples} on {len(loader)} batches."
    )
    model.train()
    device = next(model.parameters()).device

    channel_dim: int | None = None
    sample_variances: Dict[int, np.ndarray] = {}
    fallback_cursor = 0

    with torch.no_grad():
        for batch_idx, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(loader), total=len(loader), desc="Processing Batches"):
            if batch_limit is not None and batch_idx >= batch_limit:
                break

            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            preds = []
            for _ in range(k_samples):
                outputs = _forward_pass(
                    model, args, batch_x, batch_x_mark, batch_y, batch_y_mark, index
                )
                preds.append(outputs.unsqueeze(0))

            pred_stack = torch.cat(preds, dim=0)
            f_dim = -1 if args.features == "MS" else 0
            target = batch_y[:, -args.pred_len :, f_dim:]
            pred_stack = pred_stack[:, :, :, f_dim:]

            variance = torch.var(pred_stack, dim=0, unbiased=False).mean(dim=1)
            variance_np = variance.cpu().numpy()

            if channel_dim is None:
                channel_dim = variance_np.shape[1]
            elif variance_np.shape[1] != channel_dim:
                raise ValueError("Channel dimension changed across batches.")

            if index is None:
                batch_indices = np.arange(
                    fallback_cursor, fallback_cursor + variance_np.shape[0], dtype=np.int64
                )
                fallback_cursor += variance_np.shape[0]
            elif torch.is_tensor(index):
                batch_indices = index.detach().cpu().numpy().astype(np.int64, copy=False)
            else:
                batch_indices = np.asarray(index, dtype=np.int64)

            for row_idx, sample_idx in enumerate(batch_indices):
                if int(sample_idx) in sample_variances:
                    raise ValueError(f"Duplicate sample index encountered: {sample_idx}")
                sample_variances[int(sample_idx)] = variance_np[row_idx]

    if not sample_variances:
        return np.array([], dtype=np.int64), np.empty((0, 0), dtype=np.float32)

    ordered_indices = np.array(sorted(sample_variances.keys()), dtype=np.int64)
    channel_matrix = np.stack([sample_variances[int(idx)] for idx in ordered_indices])
    return ordered_indices, channel_matrix.astype(np.float32, copy=False)


def _save_difficulty(
    output_dir: Path,
    dataset: str,
    split: str,
    indices: np.ndarray,
    per_sample: np.ndarray,
    channel_scores: np.ndarray,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    idx = indices.astype(np.int64, copy=False).reshape(-1, 1)
    summary_payload = np.concatenate([idx, per_sample.reshape(-1, 1)], axis=1)

    summary_path = output_dir / f"{dataset}_{split}_mc_variance_difficulty.npy"
    channel_path = output_dir / f"{dataset}_{split}_mc_variance_channel_difficulty.npz"

    np.save(summary_path, summary_payload)
    np.savez(
        channel_path,
        indices=indices.astype(np.int64, copy=False),
        channel_difficulty=channel_scores.astype(np.float32, copy=False),
    )
    return summary_path, channel_path


def main() -> None:
    cli_args = parse_args()
    device = torch.device(cli_args.device)

    bundle = load_model_from_experiment(
        cli_args.experiment_path,
        ckpt_filename=cli_args.ckpt_filename,
        map_location=device,
        overrides={"device": str(device)},
        device=device,
    )

    print(
        f"[debug] Loaded model '{bundle.args.model}' from {bundle.checkpoint_path} onto {device}."
    )

    _update_device_flags(bundle.args, device)

    _, loader = _prepare_loader(bundle.args, cli_args.split)
    print(
        f"[debug] DataLoader ready with {len(loader)} batches (batch_size={bundle.args.batch_size})."
    )

    if hasattr(bundle.model, "prepare_dataset"):
        train_set, _ = data_provider(bundle.args, flag="train")
        val_set, _ = data_provider(bundle.args, flag="val")
        test_set, _ = data_provider(bundle.args, flag="test")
        bundle.model.prepare_dataset(train_set, val_set, test_set)

    indices, channel_variances = _collect_channel_variances(
        bundle.model,
        bundle.args,
        loader,
        cli_args.samples,
        cli_args.batch_limit,
    )

    if channel_variances.size == 0:
        raise RuntimeError("No channel variances were collected; check the loader configuration.")

    channel_difficulty = min_max_normalize(channel_variances)
    per_sample_difficulty = channel_difficulty.mean(axis=1).astype(np.float32, copy=False)

    output_dir = cli_args.output_dir.expanduser().resolve()

    summary_path, channel_path = _save_difficulty(
        output_dir,
        cli_args.dataset,
        cli_args.split,
        indices,
        per_sample_difficulty,
        channel_difficulty,
    )

    print("MC variance difficulty files written:")
    print(
        f"  channel difficulty range [{channel_difficulty.min():.4f}, {channel_difficulty.max():.4f}]"
    )
    print(
        f"  sample difficulty range  [{per_sample_difficulty.min():.4f}, {per_sample_difficulty.max():.4f}]"
    )
    print(f"  summary file -> {summary_path}")
    print(f"  channel file -> {channel_path}")


if __name__ == "__main__":
    main()
