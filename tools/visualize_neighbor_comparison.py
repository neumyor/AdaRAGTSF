#!/usr/bin/env python3
"""可视化检索增强模型的输入样本与其邻居样本的详细比较。

此脚本专注于检索模型的结果，随机选择样本并绘制多个面板：
1) 输入序列 vs. 邻居历史（用于检查相似性）。
2) 输入序列 vs. 邻居未来（可选，用于未来相似性）。
3) 邻居历史 vs. 邻居未来（邻居样本的完整视图）。
4) 预测 vs. 真实未来（模型性能）。
5) 残差分析（预测误差）。

用于检查邻居样本是否与输入样本足够相似。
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
class RetrievalResults:
    preds: np.ndarray
    trues: np.ndarray
    indices: np.ndarray
    neighbor_hist: np.ndarray | None = None
    neighbor_fut: np.ndarray | None = None


def _load_retrieval_results(results_dir: str) -> RetrievalResults:
    def _load_array(name: str) -> np.ndarray:
        path = os.path.join(results_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing required file: {path}")
        return np.load(path)

    preds = _load_array("test_pred.npy")
    trues = _load_array("test_true.npy")
    indices = _load_array("test_indices.npy")

    neighbor_hist = neighbor_fut = None
    hist_path = os.path.join(results_dir, "test_neighbor_hist.npy")
    fut_path = os.path.join(results_dir, "test_neighbor_fut.npy")
    if os.path.isfile(hist_path) and os.path.isfile(fut_path):
        neighbor_hist = np.load(hist_path)
        neighbor_fut = np.load(fut_path)
    else:
        raise FileNotFoundError(
            "Retrieval model results must include test_neighbor_hist.npy and test_neighbor_fut.npy"
        )

    return RetrievalResults(preds=preds, trues=trues, indices=indices, neighbor_hist=neighbor_hist, neighbor_fut=neighbor_fut)


def _select_positions(num_samples: int, total: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = min(num_samples, total)
    return np.sort(rng.choice(total, size=pick, replace=False))


def _make_detailed_figure(sample_id: int, input_seq: np.ndarray, neighbor_hist: np.ndarray,
                          neighbor_fut: np.ndarray, pred: np.ndarray, truth: np.ndarray,
                          args, output_path: str) -> None:
    time_hist = np.arange(len(input_seq))
    time_future = np.arange(len(pred))
    channel = args.plot_channel

    fig, axes = plt.subplots(3, 1, figsize=(12, 15), constrained_layout=True)

    # Panel 1: Input vs Neighbor Hist
    axes[0].plot(time_hist, input_seq[:, channel], label="Input", color="#1f77b4", linewidth=2)
    axes[0].plot(time_hist, neighbor_hist[:, channel], label="Neighbor Hist", color="#ff7f0e", linestyle="--", linewidth=2)
    axes[0].set_title(f"Sample {sample_id} - Input vs Neighbor Hist (channel {channel})")
    axes[0].set_xlabel("History step")
    axes[0].set_ylabel("Value")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Ground Truth vs Neighbor Fut vs Prediction
    axes[1].plot(time_future, truth[:, channel], label="Ground Truth", color="#1f77b4", linewidth=2)
    axes[1].plot(time_future, pred[:, channel], label="Prediction", color="#d62728", linewidth=2)
    if neighbor_fut is not None:
        axes[1].plot(
            time_future,
            neighbor_fut[:, channel],
            label="Neighbor Fut",
            color="#ff7f0e",
            linestyle="--",
            linewidth=2,
        )
        axes[1].set_title("Ground Truth vs Neighbor Fut vs Prediction")
    else:
        axes[1].text(
            0.5,
            0.5,
            "Neighbor Fut not available",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_title("Prediction vs Ground Truth (Neighbor Fut N/A)")
    axes[1].set_xlabel("Future step")
    axes[1].set_ylabel("Value")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Residuals
    axes[2].plot(time_future, (pred - truth)[:, channel], label="Residual", color="#d62728", linewidth=2)
    axes[2].axhline(0, color="black", linestyle="--", alpha=0.5)
    axes[2].set_title("Residuals (pred - truth)")
    axes[2].set_xlabel("Forecast step")
    axes[2].set_ylabel("Error")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"Detailed Analysis for Sample {sample_id}")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_visualize_neighbor_parser() -> argparse.ArgumentParser:
    parent = build_arg_parser(add_help=False)
    parser = argparse.ArgumentParser(
        description="Visualize detailed comparisons between input samples and their retrieved neighbors",
        parents=[parent],
    )
    parser.add_argument("--retrieval_results_dir", required=True, help="Directory containing retrieval model npy outputs")
    parser.add_argument("--output_dir", default="./test_results/neighbor_visuals", help="Directory to save figures")
    parser.add_argument("--num_samples", type=int, default=10, help="How many samples to visualize")
    parser.add_argument(
        "--plot_channel",
        type=int,
        default=-1,
        help="Channel index to visualize (-1 means last column / typical target)",
    )
    return parser


def main():
    parser = build_visualize_neighbor_parser()
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    retrieval = _load_retrieval_results(args.retrieval_results_dir)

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
        neighbor_fut = retrieval.neighbor_fut[pos] if retrieval.neighbor_fut is not None else None
        pred = retrieval.preds[pos]
        truth = retrieval.trues[pos]

        output_path = os.path.join(args.output_dir, f"sample_{sample_id}_detailed.png")
        _make_detailed_figure(
            sample_id,
            input_seq,
            neighbor_hist,
            neighbor_fut,
            pred,
            truth,
            args,
            output_path,
        )
        print(f"Saved detailed visualization: {output_path}")


if __name__ == "__main__":
    main()