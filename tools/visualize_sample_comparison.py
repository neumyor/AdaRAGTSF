#!/usr/bin/env python3
"""Visualize sample-level comparisons between a retrieval model (A) and a baseline model (B).

For each randomly selected sample (controlled by --seed), we plot three vertically stacked panels:
1) Input sequence vs. retrieval neighbor history from model A.
2) Forecasts from model A and B along with A's neighbor future and the ground-truth future.
3) Residuals (prediction minus ground truth) for both models.
"""

import argparse
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_provider.data_factory import data_provider
from run import build_arg_parser


@dataclass
class ModelResults:
    preds: np.ndarray
    trues: np.ndarray
    indices: np.ndarray
    neighbor_hist: np.ndarray | None = None
    neighbor_fut: np.ndarray | None = None


def _load_results(results_dir: str, expect_neighbors: bool) -> ModelResults:
    def _load_array(name: str) -> np.ndarray:
        path = os.path.join(results_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing required file: {path}")
        return np.load(path)

    preds = _load_array("test_pred.npy")
    trues = _load_array("test_true.npy")
    indices = _load_array("test_indices.npy")

    neighbor_hist = neighbor_fut = None
    if expect_neighbors:
        hist_path = os.path.join(results_dir, "test_neighbor_hist.npy")
        fut_path = os.path.join(results_dir, "test_neighbor_fut.npy")
        if os.path.isfile(hist_path) and os.path.isfile(fut_path):
            neighbor_hist = np.load(hist_path)
            neighbor_fut = np.load(fut_path)
        else:
            raise FileNotFoundError(
                "Retrieval model results must include test_neighbor_hist.npy and test_neighbor_fut.npy"
            )

    return ModelResults(preds=preds, trues=trues, indices=indices, neighbor_hist=neighbor_hist, neighbor_fut=neighbor_fut)


def _select_positions(num_samples: int, total: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = min(num_samples, total)
    return np.sort(rng.choice(total, size=pick, replace=False))


def _make_figure(sample_id: int, input_seq: np.ndarray, neighbor_hist: np.ndarray, neighbor_fut: np.ndarray,
                 pred_a: np.ndarray, pred_b: np.ndarray, truth: np.ndarray, args, model_a_label: str, model_b_label: str,
                 output_path: str) -> None:
    time_hist = np.arange(len(input_seq))
    time_future = np.arange(len(pred_a))
    channel = args.plot_channel

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), constrained_layout=True)

    axes[0].plot(time_hist, input_seq[:, channel], label="Input", color="#1f77b4")
    axes[0].plot(time_hist, neighbor_hist[:, channel], label=f"{model_a_label} Neighbor Hist", color="#ff7f0e", linestyle="--")
    axes[0].set_title(f"Sample {sample_id} - Input vs Neighbor Hist (channel {channel})")
    axes[0].set_xlabel("History step")
    axes[0].set_ylabel("Value")
    axes[0].legend()

    axes[1].plot(time_future, pred_a[:, channel], label=f"{model_a_label} Pred", color="#d62728")
    axes[1].plot(time_future, pred_b[:, channel], label=f"{model_b_label} Pred", color="#2ca02c")
    axes[1].plot(time_future, neighbor_fut[:, channel], label=f"{model_a_label} Neighbor Fut", color="#ff7f0e", linestyle=":")
    axes[1].plot(time_future, truth[:, channel], label="Ground Truth", color="#1f77b4")
    axes[1].set_title("Forecast vs Ground Truth")
    axes[1].set_xlabel("Forecast step")
    axes[1].set_ylabel("Value")
    axes[1].legend()

    axes[2].plot(time_future, (pred_a - truth)[:, channel], label=f"{model_a_label} Residual", color="#d62728")
    axes[2].plot(time_future, (pred_b - truth)[:, channel], label=f"{model_b_label} Residual", color="#2ca02c")
    axes[2].set_title("Residuals (pred - truth)")
    axes[2].set_xlabel("Forecast step")
    axes[2].set_ylabel("Error")
    axes[2].legend()

    fig.suptitle(f"Sample {sample_id}")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_visualize_parser() -> argparse.ArgumentParser:
    parent = build_arg_parser(add_help=False)
    parser = argparse.ArgumentParser(
        description="Visualize random samples comparing retrieval vs baseline forecasts",
        parents=[parent],
    )
    parser.add_argument("--concat_results_dir", required=True, help="Directory containing retrieval model npy outputs")
    parser.add_argument("--phase_results_dir", required=True, help="Directory containing baseline model npy outputs")
    parser.add_argument("--output_dir", default="./test_results/sample_visuals", help="Directory to save figures")
    parser.add_argument("--model_a_label", default="ModelA", help="Label for retrieval model in legends")
    parser.add_argument("--model_b_label", default="ModelB", help="Label for baseline model in legends")
    parser.add_argument("--num_samples", type=int, default=10, help="How many samples to visualize")
    parser.add_argument(
        "--plot_channel",
        type=int,
        default=-1,
        help="Channel index to visualize (-1 means last column / typical target)",
    )
    return parser


def main():
    parser = build_visualize_parser()
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    retrieval = _load_results(args.concat_results_dir, expect_neighbors=True)
    baseline = _load_results(args.phase_results_dir, expect_neighbors=False)

    if retrieval.preds.shape != baseline.preds.shape:
        raise ValueError("Prediction tensors between models must have matching shapes")

    if not np.array_equal(retrieval.indices, baseline.indices):
        raise ValueError("Sample indices mismatch between result directories")

    sample_count = retrieval.preds.shape[0]
    if args.plot_channel < 0:
        args.plot_channel = retrieval.preds.shape[-1] + args.plot_channel
    if args.plot_channel < 0 or args.plot_channel >= retrieval.preds.shape[-1]:
        raise ValueError("plot_channel is out of range")

    test_dataset, _ = data_provider(args, flag="test")

    positions = _select_positions(args.num_samples, sample_count, args.seed)

    for pos in positions:
        sample_id = int(retrieval.indices[pos])
        if sample_id >= len(test_dataset):
            raise IndexError(f"Sample index {sample_id} exceeds dataset length {len(test_dataset)}")
        _, input_seq, _, _, _ = test_dataset[sample_id]
        input_seq = input_seq.astype(np.float32)
        neighbor_hist = retrieval.neighbor_hist[pos]
        neighbor_fut = retrieval.neighbor_fut[pos]
        pred_a = retrieval.preds[pos]
        pred_b = baseline.preds[pos]
        truth = retrieval.trues[pos]

        output_path = os.path.join(args.output_dir, f"sample_{sample_id}.png")
        _make_figure(
            sample_id,
            input_seq,
            neighbor_hist,
            neighbor_fut,
            pred_a,
            pred_b,
            truth,
            args,
            args.model_a_label,
            args.model_b_label,
            output_path,
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
