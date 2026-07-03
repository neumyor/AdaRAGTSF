"""Monte Carlo Dropout evaluation utilities for saved experiments.

This script loads a trained model from a logged experiment directory,
reconstructs its original hyper-parameters, rebuilds the matching test data
loader, and then keeps Dropout layers active while producing K stochastic
predictions per sample.  The script reports the mean MSE across the K runs,
computes the predictive variance, and finally emits a scatter plot showing
how the two metrics correlate.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable, Tuple
from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import sys

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from data_provider.data_factory import data_provider
from exp.exp_long_term_forecasting import RETRIEVAL_MODELS
from tools.experiment_loader import load_model_from_experiment


def parse_cli_arguments() -> argparse.Namespace:
    """Create the CLI parser and capture user-provided options."""

    parser = argparse.ArgumentParser(description="Monte Carlo Dropout analyzer")
    parser.add_argument(
        "--experiment_path",
        required=True,
        help="Experiment directory (or direct checkpoint path) under outputs/",
    )
    parser.add_argument(
        "--ckpt_filename",
        default="checkpoint.pth",
        help="Checkpoint file name searched inside the experiment directory",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of stochastic forward passes per input sample (K)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device used for inference (e.g., cpu, cuda:0)",
    )
    parser.add_argument(
        "--batch_limit",
        type=int,
        default=None,
        help="Optional cap on processed batches (debugging aid)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for the scatter plot (defaults into experiment dir)",
    )
    parser.add_argument(
        "--improvement_file",
        default=None,
        help="Optional improvement JSONL (like compare_sample_improvement output) for variance correlation.",
    )
    parser.add_argument(
        "--improvement_split",
        default="test",
        help="Split label to filter inside the improvement JSONL (default: test)",
    )
    parser.add_argument(
        "--variance_bins",
        type=int,
        default=10,
        help="Number of evenly spaced bins for variance quantization (default: 10)",
    )
    return parser.parse_args()


def _update_device_flags(args: argparse.Namespace, device: torch.device) -> None:
    """Ensure common device-related flags exist on the args namespace."""

    use_gpu = device.type == "cuda"
    args.device = str(device)
    args.use_gpu = use_gpu
    if use_gpu:
        args.gpu = device.index or 0
    else:
        args.gpu = None


def _prepare_test_loader(args: argparse.Namespace):
    """Instantiate the test dataset/loader pair based on saved arguments."""

    test_set, test_loader = data_provider(args, flag="test")
    print(
        f"[debug] Test dataset loaded from {getattr(args, 'root_path', 'N/A')}/{getattr(args, 'data_path', 'N/A')} "
        f"with {len(test_set)} samples."
    )
    return test_set, test_loader


def _forward_pass(
    model: nn.Module,
    args: argparse.Namespace,
    batch_x: torch.Tensor,
    batch_x_mark: torch.Tensor,
    batch_y: torch.Tensor,
    batch_y_mark: torch.Tensor,
    index,
) -> torch.Tensor:
    """Perform a single stochastic forward pass with Dropout active."""

    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
    dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_inp], dim=1)

    if args.model in RETRIEVAL_MODELS:
        outputs = model(batch_x, index, mode="test")
    else:
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    return outputs[:, -args.pred_len :, :]


def _collect_mc_statistics(
    model: nn.Module,
    args: argparse.Namespace,
    loader,
    k_samples: int,
    batch_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run K stochastic passes per channel-sample and compute mean MSE & variance."""

    print(
        f"[debug] Starting MC sampling with K={k_samples} on {len(loader)} batches (batch_size={args.batch_size})."
    )
    model.train()
    device = next(model.parameters()).device
    mean_mse_records = []
    variance_records = []
    sample_idx_records = []
    channel_idx_records = []

    with torch.no_grad():
        for batch_idx, (index, batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(
            enumerate(loader), total=len(loader), desc="MC Dropout Batches"
        ):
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

            # Treat every channel as an independent sample by keeping the channel
            # dimension until the very end (mirrors generate_difficulty logic).
            squared_error = (pred_stack - target.unsqueeze(0)) ** 2
            mse_per_run = squared_error.mean(dim=2)  # average over prediction steps
            mean_mse = mse_per_run.mean(dim=0)  # (batch, channels)

            pred_variance = torch.var(pred_stack, dim=0, unbiased=False).mean(dim=1)  # (batch, channels)

            mean_mse_records.append(mean_mse.reshape(-1).cpu().numpy())
            variance_records.append(pred_variance.reshape(-1).cpu().numpy())

            if index is None:
                batch_indices = np.arange(batch_idx * batch_x.size(0), batch_idx * batch_x.size(0) + batch_x.size(0))
            elif torch.is_tensor(index):
                batch_indices = index.detach().cpu().numpy()
            else:
                batch_indices = np.asarray(index)
            batch_indices = batch_indices.astype(np.int64, copy=False)

            channels = pred_stack.shape[-1]
            sample_idx_records.append(np.repeat(batch_indices, channels))
            channel_idx_records.append(np.tile(np.arange(channels), len(batch_indices)))

    concatenated_mse = np.concatenate(mean_mse_records) if mean_mse_records else np.array([])
    concatenated_var = np.concatenate(variance_records) if variance_records else np.array([])
    concatenated_samples = np.concatenate(sample_idx_records) if sample_idx_records else np.array([], dtype=np.int64)
    concatenated_channels = np.concatenate(channel_idx_records) if channel_idx_records else np.array([], dtype=np.int64)
    print(f"[debug] Aggregated {concatenated_mse.size} channel-level samples for statistics.")
    return concatenated_mse, concatenated_var, concatenated_samples, concatenated_channels


def _ensure_output_path(path: str) -> None:
    """Create parent folders for the requested scatter plot path."""

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def plot_scatter(
    x_values: Iterable[float],
    y_values: Iterable[float],
    output_path: str,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    """Render and store a generic scatter plot for the provided vectors."""

    _ensure_output_path(output_path)
    plt.figure(figsize=(8, 6))
    plt.scatter(x_values, y_values, s=12, alpha=0.6)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_line(
    x_values: Iterable[float],
    y_values: Iterable[float],
    output_path: str,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    """Render and store a line plot for the provided vectors."""

    _ensure_output_path(output_path)
    plt.figure(figsize=(8, 6))
    plt.plot(x_values, y_values, marker="o")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _load_improvement_scores(path: str, split: str) -> Dict[int, np.ndarray]:
    """Load per-sample channel improvement labels from a JSONL file."""

    lookup: Dict[int, np.ndarray] = {}
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("split") != split:
                continue
            idx = int(record["sample_idx"])
            arr = np.asarray(record.get("channel_relative_improvement", []), dtype=np.float32)
            lookup[idx] = arr
    if not lookup:
        raise ValueError(f"No records found for split '{split}' in {path}")
    return lookup


def _align_improvement_with_variance(
    sample_ids: np.ndarray,
    channel_ids: np.ndarray,
    improvement_lookup: Dict[int, np.ndarray],
) -> np.ndarray:
    """Return a flattened improvement vector aligned with channel-level stats."""

    expected_samples = np.unique(sample_ids)
    improvement_samples = np.array(sorted(improvement_lookup.keys()), dtype=np.int64)
    if expected_samples.size != improvement_samples.size:
        raise ValueError(
            f"Sample count mismatch (MC={expected_samples.size}, improvement={improvement_samples.size})."
        )
    missing = set(expected_samples.tolist()) - set(improvement_lookup.keys())
    if missing:
        raise KeyError(f"Improvement file missing sample indices: {sorted(list(missing))[:10]} ...")

    channel_dim = int(channel_ids.max()) + 1 if channel_ids.size else 0
    for sample_idx, arr in improvement_lookup.items():
        if channel_dim and arr.size != channel_dim:
            raise ValueError(
                f"Sample {sample_idx} improvement channel count {arr.size} != expected {channel_dim}"
            )

    aligned = np.empty_like(sample_ids, dtype=np.float32)
    for i, (s_idx, c_idx) in enumerate(zip(sample_ids, channel_ids)):
        aligned[i] = improvement_lookup[int(s_idx)][int(c_idx)]
    return aligned


def _compute_binwise_positive_ratio(
    variances: np.ndarray,
    improvement_values: np.ndarray,
    bin_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bucket variance into bins and compute fraction of positive improvements per bin."""

    if variances.size == 0:
        return np.array([]), np.array([])

    vmin, vmax = variances.min(), variances.max()
    if np.isclose(vmin, vmax):
        bins = np.array([vmin, vmax + 1e-6])
    else:
        bins = np.linspace(vmin, vmax, bin_count + 1)

    bin_indices = np.digitize(variances, bins, right=True) - 1
    bin_indices = np.clip(bin_indices, 0, len(bins) - 2)

    ratios = []
    centers = []
    for b in range(len(bins) - 1):
        mask = bin_indices == b
        if not np.any(mask):
            ratios.append(0.0)
        else:
            ratios.append(float(np.mean(improvement_values[mask] > 0)))
        centers.append((bins[b] + bins[b + 1]) / 2.0)

    return np.asarray(centers), np.asarray(ratios, dtype=np.float32)


def main() -> None:
    """CLI entry point encapsulating the full Monte Carlo Dropout pipeline."""

    cli_args = parse_cli_arguments()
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
    print(
        f"[debug] Dataset root: {getattr(bundle.args, 'root_path', 'N/A')}, "
        f"file: {getattr(bundle.args, 'data_path', 'N/A')}"
    )
    print(
        f"[debug] Sequence lengths -> seq_len: {bundle.args.seq_len}, label_len: {bundle.args.label_len}, pred_len: {bundle.args.pred_len}"
    )

    _update_device_flags(bundle.args, device)

    test_set, test_loader = _prepare_test_loader(bundle.args)
    print(
        f"[debug] Test DataLoader ready with {len(test_loader)} batches (batch_size={bundle.args.batch_size})."
    )

    if hasattr(bundle.model, "prepare_dataset"):
        train_set, train_loader = data_provider(bundle.args, flag="train")
        val_set, val_loader = data_provider(bundle.args, flag="val")
        bundle.model.prepare_dataset(train_set, val_set, test_set)

    mean_mse, variances, sample_ids, channel_ids = _collect_mc_statistics(
        bundle.model,
        bundle.args,
        test_loader,
        cli_args.samples,
        cli_args.batch_limit,
    )

    print(
        "[debug] Monte Carlo sampling finished; proceeding to scatter plot generation."
    )

    output_path = cli_args.output or os.path.join(
        bundle.exp_dir,
        f"mc_dropout_scatter_k{cli_args.samples}.png",
    )
    plot_scatter(
        mean_mse,
        variances,
        output_path,
        x_label="Mean MSE across K stochastic passes",
        y_label="Prediction variance across K stochastic passes",
        title="Monte Carlo Dropout Uncertainty vs Error",
    )

    if cli_args.improvement_file:
        print(
            f"[debug] Loading improvement labels from {cli_args.improvement_file} (split={cli_args.improvement_split})."
        )
        improvement_lookup = _load_improvement_scores(
            cli_args.improvement_file, cli_args.improvement_split
        )

        improvement_values = _align_improvement_with_variance(
            sample_ids, channel_ids, improvement_lookup
        )

        if improvement_values.size != variances.size:
            raise ValueError(
                "Improvement entries do not align with MC variance samples after flattening."
            )

        improvement_plot = os.path.join(
            bundle.exp_dir,
            f"mc_dropout_improvement_vs_variance_k{cli_args.samples}.png",
        )
        plot_scatter(
            improvement_values,
            variances,
            improvement_plot,
            x_label="Channel-wise improvement indicator",
            y_label="Prediction variance across K stochastic passes",
            title="Improvement vs MC Dropout Variance",
        )
        print(
            f"[debug] Improvement correlation scatter saved to {improvement_plot}."
        )

        centers, ratios = _compute_binwise_positive_ratio(
            variances, improvement_values, cli_args.variance_bins
        )
        bin_plot = os.path.join(
            bundle.exp_dir,
            f"mc_dropout_variance_bins_k{cli_args.samples}.png",
        )
        plot_line(
            centers,
            ratios,
            bin_plot,
            x_label="Prediction variance bin center",
            y_label="Fraction of channels with improvement > 0",
            title="Improvement frequency vs MC variance",
        )
        print(f"[debug] Variance bin line plot saved to {bin_plot}.")

    print(
        f"Processed {len(mean_mse)} channel-level samples with K={cli_args.samples}. Scatter saved to {output_path}."
    )


if __name__ == "__main__":
    main()
