import sys
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import torch
import numpy as np
import matplotlib.pyplot as plt
from easydict import EasyDict as edict
from data_provider.data_factory import data_provider





# Central configuration for paths and analysis knobs.
@dataclass
class AnalysisConfig:
    data_split: str = "test"
    neighbor_results_dir: str = (
        "/home/wangjing/RAFLib/logs/ConcatRA/long_term_forecast_09-12-54_"
        "ConcatRA_custom_weather_192_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_"
        "expand2_dc4_fc1_ebtimeF_0/results"
    )
    plots_dir: str = os.path.join(PROJECT_ROOT, "analysis_plots_weather")
    top_k: int = 3


def build_data_args() -> edict:
    """Create the EasyDict configuration consumed by data_provider.

    Returns:
        edict: Dataset metadata covering file paths, feature layout, and sequence lengths.
    """
    return edict(
        {
            "data": "custom",
            "root_path": "/home/wangjing/RAFLib/data/weather/",
            "data_path": "weather.csv",
            "features": "M",
            "target": "OT",
            "freq": "h",
            "batch_size": 16,
            "augmentation_ratio": 0.0,
            "num_workers": 4,
            "log_root": "/home/wangjing/RAFLib/logs/PhaseFormerRun",
            "inverse": False,
            "enc_in": 21,
            "dec_in": 21,
            "c_out": 21,
            "seq_len": 192,
            "label_len": 48,
            "pred_len": 96,
        }
    )


# Aggregated tensors from the main pass, bundled for downstream use.
@dataclass
class AnalysisResult:
    mean_gap: torch.Tensor
    std_gap: torch.Tensor
    hist_mean: torch.Tensor
    fut_mean: torch.Tensor
    hist_std: torch.Tensor
    fut_std: torch.Tensor
    sample_ids: torch.Tensor
    channel_ids: torch.Tensor
    neighbor_mean_gap: Optional[torch.Tensor] = None
    neighbor_std_gap: Optional[torch.Tensor] = None
    neighbor_true_mean: Optional[torch.Tensor] = None
    neighbor_pred_mean: Optional[torch.Tensor] = None
    neighbor_true_std: Optional[torch.Tensor] = None
    neighbor_pred_std: Optional[torch.Tensor] = None
    blend_mean_gap: Optional[torch.Tensor] = None
    combo_mean_components: Optional[torch.Tensor] = None
    combo_std_components: Optional[torch.Tensor] = None
    combo_targets_mean: Optional[torch.Tensor] = None
    combo_targets_std: Optional[torch.Tensor] = None


def _load_neighbor_lookup(folder: str, split: str) -> Dict[int, Dict[str, np.ndarray]]:
    """Load neighbor history/future arrays from disk and index them by dataset row.

    Args:
        folder: Directory that holds *_neighbor_*.npy artifacts.
        split: Dataset split name used in the artifact filenames.

    Returns:
        Dict mapping dataset index -> {"hist": np.ndarray, "fut": np.ndarray}.
        Empty dict if files are missing or inconsistent.
    """
    if not folder:
        return {}
    folder = os.path.abspath(folder)
    hist_path = os.path.join(folder, f"{split}_neighbor_hist.npy")
    fut_path = os.path.join(folder, f"{split}_neighbor_fut.npy")
    idx_path = os.path.join(folder, f"{split}_indices.npy")
    if not (os.path.isfile(hist_path) and os.path.isfile(fut_path) and os.path.isfile(idx_path)):
        print(f"Neighbor artifacts not found under {folder}; skipping neighbor analysis.")
        return {}
    try:
        neighbor_hist = np.load(hist_path, allow_pickle=False)
        neighbor_fut = np.load(fut_path, allow_pickle=False)
        neighbor_idx = np.load(idx_path, allow_pickle=False).reshape(-1)
    except Exception as exc:
        print(f"Failed to load neighbor artifacts from {folder}: {exc}")
        return {}
    if neighbor_hist.shape[0] != neighbor_idx.shape[0] or neighbor_fut.shape[0] != neighbor_idx.shape[0]:
        print("Neighbor arrays do not align in length; skipping neighbor analysis.")
        return {}
    lookup: Dict[int, Dict[str, np.ndarray]] = {}
    for pos, dataset_idx in enumerate(neighbor_idx.tolist()):
        lookup[int(dataset_idx)] = {
            "hist": neighbor_hist[pos],
            "fut": neighbor_fut[pos],
        }
    print(f"Loaded neighbor sequences for {len(lookup)} samples from {folder}")
    return lookup


def _select_primary_neighbor(arr: np.ndarray) -> Optional[np.ndarray]:
    """Pick the first neighbor sequence from a stack.

    Args:
        arr: Neighbor tensor possibly containing multiple candidates.

    Returns:
        np.ndarray containing the first neighbor, or None when unavailable.
    """
    if arr is None:
        return None
    tensor = np.asarray(arr)
    if tensor.ndim >= 3:
        tensor = tensor[0]
    return tensor


def _align_sequence_shape(tensor: np.ndarray, expected_len: int, channels: int) -> Optional[torch.Tensor]:
    """Ensure a neighbor tensor matches (pred_len, channels) layout.

    Args:
        tensor: Raw neighbor sequence.
        expected_len: Desired time dimension.
        channels: Desired feature dimension.

    Returns:
        torch.Tensor with shape (expected_len, channels) or None if reshape fails.
    """
    if tensor is None:
        return None
    t = torch.as_tensor(tensor, dtype=torch.float32)
    if t.ndimension() != 2:
        return None
    if t.shape[0] == channels and t.shape[1] == expected_len:
        t = t.transpose(0, 1)
    if t.shape[0] != expected_len or t.shape[1] != channels:
        min_len = min(expected_len, t.shape[0])
        min_ch = min(channels, t.shape[1])
        t = t[:min_len, :min_ch]
        if t.shape[0] != expected_len or t.shape[1] != channels:
            return None
    return t


def summarize_tensor(name: str, tensor: torch.Tensor) -> None:
    """Print descriptive statistics for a tensor.

    Args:
        name: Label describing the metric.
        tensor: Tensor to be summarized; will be converted via cpu().numpy().
    """
    tensor_np = tensor.cpu().numpy()
    flat = tensor_np.reshape(-1)
    summary = {
        "mean": f"{float(flat.mean()):.3f}",
        "median": f"{float(np.median(flat)):.3f}",
        "std": f"{float(flat.std()):.3f}",
        "p90": f"{float(np.percentile(flat, 90)):.3f}",
        "p99": f"{float(np.percentile(flat, 99)):.3f}",
        "max": f"{float(flat.max()):.3f}",
    }
    print(f"{name} summary: {summary}")


def analyze_data(
    data_loader: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    data_args: edict,
    neighbor_lookup: Dict[int, Dict[str, np.ndarray]],
) -> AnalysisResult:
    """Iterate the dataloader once to accumulate history/future statistics.

    Args:
        data_loader: Iterable yielding (idx, x, y, ...).
        data_args: Hyperparameters describing sequence lengths and channel counts.
        neighbor_lookup: Optional neighbor cache for sample-wise comparisons.

    Returns:
        AnalysisResult bundling all tensor aggregates for downstream plotting.
    """
    all_mean_diffs: List[torch.Tensor] = []
    all_std_diffs: List[torch.Tensor] = []
    all_hist_means: List[torch.Tensor] = []
    all_hist_stds: List[torch.Tensor] = []
    all_fut_means: List[torch.Tensor] = []
    all_fut_stds: List[torch.Tensor] = []
    all_sample_ids: List[torch.Tensor] = []
    all_channel_ids: List[torch.Tensor] = []
    neighbor_mean_diffs: List[torch.Tensor] = []
    neighbor_std_diffs: List[torch.Tensor] = []
    neighbor_true_mean_vals: List[torch.Tensor] = []
    neighbor_pred_mean_vals: List[torch.Tensor] = []
    neighbor_true_std_vals: List[torch.Tensor] = []
    neighbor_pred_std_vals: List[torch.Tensor] = []
    blend_mean_diffs: List[torch.Tensor] = []
    combo_mean_components: List[torch.Tensor] = []
    combo_std_components: List[torch.Tensor] = []
    combo_targets_mean: List[torch.Tensor] = []
    combo_targets_std: List[torch.Tensor] = []

    with torch.no_grad():
        # Iterate once over the dataloader to compute all statistics.
        for batch_idx, batch_x, batch_y, _, _ in data_loader:
            batch_x = torch.as_tensor(batch_x, dtype=torch.float32)
            batch_y = torch.as_tensor(batch_y, dtype=torch.float32)
            batch_idx = torch.as_tensor(batch_idx, dtype=torch.long)

            fut_seq = batch_y[:, -data_args.pred_len :, :]
            # Split multi-channel series into independent sequences per channel.
            hist_split = batch_x.permute(0, 2, 1).contiguous().view(-1, batch_x.shape[1])
            fut_split = fut_seq.permute(0, 2, 1).contiguous().view(-1, fut_seq.shape[1])

            hist_mean = hist_split.mean(dim=1)
            hist_std = hist_split.std(dim=1, unbiased=False)
            fut_mean = fut_split.mean(dim=1)
            fut_std = fut_split.std(dim=1, unbiased=False)

            all_mean_diffs.append((fut_mean - hist_mean).abs())
            all_std_diffs.append((fut_std - hist_std).abs())
            all_hist_means.append(hist_mean)
            all_hist_stds.append(hist_std)
            all_fut_means.append(fut_mean)
            all_fut_stds.append(fut_std)

            sample_idx_mat = batch_idx.unsqueeze(1).expand(-1, batch_x.shape[-1])
            channel_idx_mat = (
                torch.arange(batch_x.shape[-1], dtype=torch.long, device=batch_x.device)
                .unsqueeze(0)
                .expand(batch_x.shape[0], -1)
            )
            all_sample_ids.append(sample_idx_mat.clone())
            all_channel_ids.append(channel_idx_mat.clone())

            if not neighbor_lookup:
                continue

            for sample_pos in range(batch_x.shape[0]):
                dataset_idx = int(batch_idx[sample_pos].item())
                neighbor_entry = neighbor_lookup.get(dataset_idx)
                if not neighbor_entry:
                    continue
                hist_neighbor_raw = _select_primary_neighbor(neighbor_entry.get("hist"))
                fut_neighbor_raw = _select_primary_neighbor(neighbor_entry.get("fut"))
                if hist_neighbor_raw is None or fut_neighbor_raw is None:
                    continue
                neighbor_hist_tensor = _align_sequence_shape(
                    hist_neighbor_raw,
                    expected_len=data_args.seq_len,
                    channels=batch_x.shape[2],
                )
                fut_neighbor_tensor = _align_sequence_shape(
                    fut_neighbor_raw,
                    expected_len=data_args.pred_len,
                    channels=batch_x.shape[2],
                )
                if neighbor_hist_tensor is None or fut_neighbor_tensor is None:
                    continue
                neighbor_hist_tensor = neighbor_hist_tensor.to(batch_x.device)
                fut_neighbor_tensor = fut_neighbor_tensor.to(fut_seq.device)
                true_future = fut_seq[sample_pos]
                current_history = batch_x[sample_pos]
                current_hist_mean = current_history.mean(dim=0)
                current_hist_std = current_history.std(dim=0, unbiased=False)
                neighbor_mean = fut_neighbor_tensor.mean(dim=0)
                neighbor_std = fut_neighbor_tensor.std(dim=0, unbiased=False)
                neighbor_hist_mean = neighbor_hist_tensor.mean(dim=0)
                neighbor_hist_std = neighbor_hist_tensor.std(dim=0, unbiased=False)
                true_mean = true_future.mean(dim=0)
                true_std = true_future.std(dim=0, unbiased=False)
                neighbor_mean_diffs.append((neighbor_mean - true_mean).abs())
                neighbor_std_diffs.append((neighbor_std - true_std).abs())
                neighbor_true_mean_vals.append(true_mean)
                neighbor_pred_mean_vals.append(neighbor_mean)
                neighbor_true_std_vals.append(true_std)
                neighbor_pred_std_vals.append(neighbor_std)
                blend_estimate = current_hist_mean - neighbor_hist_mean + neighbor_mean
                blend_mean_diffs.append((blend_estimate - true_mean).abs())
                combo_mean_components.append(
                    torch.stack(
                        [current_hist_mean, neighbor_hist_mean, neighbor_mean],
                        dim=1,
                    )
                )
                combo_std_components.append(
                    torch.stack(
                        [current_hist_std, neighbor_hist_std, neighbor_std],
                        dim=1,
                    )
                )
                combo_targets_mean.append(true_mean)
                combo_targets_std.append(true_std)

    mean_gap = torch.cat(all_mean_diffs, dim=0)
    std_gap = torch.cat(all_std_diffs, dim=0)
    hist_mean_flat = torch.cat(all_hist_means, dim=0)
    fut_mean_flat = torch.cat(all_fut_means, dim=0)
    hist_std_flat = torch.cat(all_hist_stds, dim=0)
    fut_std_flat = torch.cat(all_fut_stds, dim=0)
    sample_ids_flat = torch.cat(all_sample_ids, dim=0).reshape(-1)
    channel_ids_flat = torch.cat(all_channel_ids, dim=0).reshape(-1)

    neighbor_mean_gap = torch.cat(neighbor_mean_diffs, dim=0) if neighbor_mean_diffs else None
    neighbor_std_gap = torch.cat(neighbor_std_diffs, dim=0) if neighbor_std_diffs else None
    neighbor_true_mean_flat = torch.cat(neighbor_true_mean_vals, dim=0) if neighbor_true_mean_vals else None
    neighbor_pred_mean_flat = torch.cat(neighbor_pred_mean_vals, dim=0) if neighbor_pred_mean_vals else None
    neighbor_true_std_flat = torch.cat(neighbor_true_std_vals, dim=0) if neighbor_true_std_vals else None
    neighbor_pred_std_flat = torch.cat(neighbor_pred_std_vals, dim=0) if neighbor_pred_std_vals else None
    blend_mean_gap = torch.cat(blend_mean_diffs, dim=0) if blend_mean_diffs else None
    combo_mean_components_flat = (
        torch.cat(combo_mean_components, dim=0).cpu() if combo_mean_components else None
    )
    combo_std_components_flat = (
        torch.cat(combo_std_components, dim=0).cpu() if combo_std_components else None
    )
    combo_targets_mean_flat = (
        torch.cat(combo_targets_mean, dim=0).cpu() if combo_targets_mean else None
    )
    combo_targets_std_flat = (
        torch.cat(combo_targets_std, dim=0).cpu() if combo_targets_std else None
    )

    return AnalysisResult(
        mean_gap=mean_gap,
        std_gap=std_gap,
        hist_mean=hist_mean_flat,
        fut_mean=fut_mean_flat,
        hist_std=hist_std_flat,
        fut_std=fut_std_flat,
        sample_ids=sample_ids_flat,
        channel_ids=channel_ids_flat,
        neighbor_mean_gap=neighbor_mean_gap,
        neighbor_std_gap=neighbor_std_gap,
        neighbor_true_mean=neighbor_true_mean_flat,
        neighbor_pred_mean=neighbor_pred_mean_flat,
        neighbor_true_std=neighbor_true_std_flat,
        neighbor_pred_std=neighbor_pred_std_flat,
        blend_mean_gap=blend_mean_gap,
        combo_mean_components=combo_mean_components_flat,
        combo_std_components=combo_std_components_flat,
        combo_targets_mean=combo_targets_mean_flat,
        combo_targets_std=combo_targets_std_flat,
    )


def report_statistics(result: AnalysisResult) -> None:
    """Emit scalar summaries for the computed metric gaps.

    Args:
        result: Aggregated statistics from analyze_data().
    """
    summarize_tensor("Mean gap (|future - history|)", result.mean_gap)
    summarize_tensor("Std gap (|future - history|)", result.std_gap)
    if result.neighbor_mean_gap is not None:
        summarize_tensor(
            "Neighbor mean gap (|neighbor future - true future|)",
            result.neighbor_mean_gap,
        )
    if result.neighbor_std_gap is not None:
        summarize_tensor(
            "Neighbor std gap (|neighbor future - true future|)",
            result.neighbor_std_gap,
        )
    if result.blend_mean_gap is not None:
        summarize_tensor(
            "Blend mean gap (hist_cur - hist_neigh + fut_neigh vs true)",
            result.blend_mean_gap,
        )


def generate_distribution_plots(result: AnalysisResult, config: AnalysisConfig) -> None:
    """Create histogram and scatter plots for history vs. future gaps.

    Args:
        result: AnalysisResult containing all tensors to visualize.
        config: Plotting configuration with output directory info.
    """
    os.makedirs(config.plots_dir, exist_ok=True)
    mean_gap_np = result.mean_gap.cpu().numpy().reshape(-1)
    std_gap_np = result.std_gap.cpu().numpy().reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(mean_gap_np, bins=50, color="#4C72B0", alpha=0.85)
    axes[0].set_title("|Future mean - History mean|")
    axes[0].set_xlabel("Absolute gap")
    axes[0].set_ylabel("Count")
    axes[1].hist(std_gap_np, bins=50, color="#DD8452", alpha=0.85)
    axes[1].set_title("|Future std - History std|")
    axes[1].set_xlabel("Absolute gap")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    hist_path = os.path.join(config.plots_dir, "hist_vs_std_gap.png")
    fig.savefig(hist_path, dpi=200)
    plt.close(fig)

    fig_scatter, axes_scatter = plt.subplots(1, 2, figsize=(12, 5))
    hist_mean_np = result.hist_mean.cpu().numpy().reshape(-1)
    fut_mean_np = result.fut_mean.cpu().numpy().reshape(-1)
    hist_std_np = result.hist_std.cpu().numpy().reshape(-1)
    fut_std_np = result.fut_std.cpu().numpy().reshape(-1)

    axes_scatter[0].scatter(hist_mean_np, fut_mean_np, s=6, alpha=0.2, color="#4C72B0")
    min_mean = float(min(hist_mean_np.min(), fut_mean_np.min()))
    max_mean = float(max(hist_mean_np.max(), fut_mean_np.max()))
    axes_scatter[0].plot([min_mean, max_mean], [min_mean, max_mean], color="black", linestyle="--", linewidth=1)
    axes_scatter[0].set_title("Future vs History Means")
    axes_scatter[0].set_xlabel("History mean")
    axes_scatter[0].set_ylabel("Future mean")

    axes_scatter[1].scatter(hist_std_np, fut_std_np, s=6, alpha=0.2, color="#DD8452")
    min_std = float(min(hist_std_np.min(), fut_std_np.min()))
    max_std = float(max(hist_std_np.max(), fut_std_np.max()))
    axes_scatter[1].plot([min_std, max_std], [min_std, max_std], color="black", linestyle="--", linewidth=1)
    axes_scatter[1].set_title("Future vs History Stds")
    axes_scatter[1].set_xlabel("History std")
    axes_scatter[1].set_ylabel("Future std")

    fig_scatter.tight_layout()
    scatter_path = os.path.join(config.plots_dir, "scatter_mean_std.png")
    fig_scatter.savefig(scatter_path, dpi=200)
    plt.close(fig_scatter)

    print("Saved histogram plot to:", hist_path)
    print("Saved scatter plot to:", scatter_path)

    if result.neighbor_mean_gap is None or result.neighbor_std_gap is None:
        return

    neighbor_mean_np = result.neighbor_mean_gap.cpu().numpy().reshape(-1)
    neighbor_std_np = result.neighbor_std_gap.cpu().numpy().reshape(-1)
    fig_neighbor, axes_neighbor = plt.subplots(1, 2, figsize=(12, 4))
    axes_neighbor[0].hist(neighbor_mean_np, bins=50, color="#55A868", alpha=0.85)
    axes_neighbor[0].set_title("|Neighbor future mean - True future mean|")
    axes_neighbor[0].set_xlabel("Absolute gap")
    axes_neighbor[0].set_ylabel("Count")
    axes_neighbor[1].hist(neighbor_std_np, bins=50, color="#C44E52", alpha=0.85)
    axes_neighbor[1].set_title("|Neighbor future std - True future std|")
    axes_neighbor[1].set_xlabel("Absolute gap")
    axes_neighbor[1].set_ylabel("Count")
    fig_neighbor.tight_layout()
    neighbor_hist_path = os.path.join(config.plots_dir, "neighbor_hist_vs_std_gap.png")
    fig_neighbor.savefig(neighbor_hist_path, dpi=200)
    plt.close(fig_neighbor)

    if (
        result.neighbor_true_mean is None
        or result.neighbor_pred_mean is None
        or result.neighbor_true_std is None
        or result.neighbor_pred_std is None
    ):
        print("Neighbor statistics present but insufficient for scatter plotting.")
        return

    fig_neighbor_scatter, axes_neighbor_scatter = plt.subplots(1, 2, figsize=(12, 5))
    true_mean_np = result.neighbor_true_mean.cpu().numpy().reshape(-1)
    pred_mean_np = result.neighbor_pred_mean.cpu().numpy().reshape(-1)
    true_std_np = result.neighbor_true_std.cpu().numpy().reshape(-1)
    pred_std_np = result.neighbor_pred_std.cpu().numpy().reshape(-1)
    axes_neighbor_scatter[0].scatter(true_mean_np, pred_mean_np, s=6, alpha=0.2, color="#55A868")
    min_mean_ref = float(min(true_mean_np.min(), pred_mean_np.min()))
    max_mean_ref = float(max(true_mean_np.max(), pred_mean_np.max()))
    axes_neighbor_scatter[0].plot([min_mean_ref, max_mean_ref], [min_mean_ref, max_mean_ref], color="black", linestyle="--", linewidth=1)
    axes_neighbor_scatter[0].set_title("Neighbor vs True Future Means")
    axes_neighbor_scatter[0].set_xlabel("True future mean")
    axes_neighbor_scatter[0].set_ylabel("Neighbor future mean")

    axes_neighbor_scatter[1].scatter(true_std_np, pred_std_np, s=6, alpha=0.2, color="#C44E52")
    min_std_ref = float(min(true_std_np.min(), pred_std_np.min()))
    max_std_ref = float(max(true_std_np.max(), pred_std_np.max()))
    axes_neighbor_scatter[1].plot([min_std_ref, max_std_ref], [min_std_ref, max_std_ref], color="black", linestyle="--", linewidth=1)
    axes_neighbor_scatter[1].set_title("Neighbor vs True Future Stds")
    axes_neighbor_scatter[1].set_xlabel("True future std")
    axes_neighbor_scatter[1].set_ylabel("Neighbor future std")

    fig_neighbor_scatter.tight_layout()
    neighbor_scatter_path = os.path.join(config.plots_dir, "neighbor_scatter_mean_std.png")
    fig_neighbor_scatter.savefig(neighbor_scatter_path, dpi=200)
    plt.close(fig_neighbor_scatter)
    print("Saved neighbor histogram plot to:", neighbor_hist_path)
    print("Saved neighbor scatter plot to:", neighbor_scatter_path)


def search_statistic_combinations(result: AnalysisResult, step: float = 0.1) -> None:
    """Grid search convex weights that best approximate true future stats.

    Args:
        result: AnalysisResult providing per-channel statistic tuples.
        step: Resolution for the barycentric weight grid (default 0.1).
    """

    def _build_weight_grid(resolution: float) -> torch.Tensor:
        points = torch.arange(0.0, 1.0 + 1e-9, resolution)
        combos: List[torch.Tensor] = []
        for w_hist in points:
            for w_neigh_hist in points:
                w_neigh_fut = 1.0 - w_hist - w_neigh_hist
                if w_neigh_fut < -1e-8:
                    continue
                combos.append(torch.tensor([w_hist.item(), w_neigh_hist.item(), float(w_neigh_fut)], dtype=torch.float32))
        if not combos:
            return torch.empty(0, 3)
        return torch.stack(combos, dim=0)

    weight_grid = _build_weight_grid(step)
    if weight_grid.numel() == 0:
        print("Statistic combination search skipped: empty weight grid.")
        return

    def _evaluate(feature_matrix: torch.Tensor, targets: torch.Tensor, label: str) -> None:
        if feature_matrix is None or targets is None or feature_matrix.numel() == 0:
            print(f"Statistic combination search skipped for {label}: missing inputs.")
            return
        device = feature_matrix.device
        best_mae = float("inf")
        best_weight = None
        for weight in weight_grid:
            preds = feature_matrix.matmul(weight.to(device))
            mae = torch.mean(torch.abs(preds - targets))
            if float(mae) < best_mae:
                best_mae = float(mae)
                best_weight = weight
        if best_weight is None:
            print(f"Statistic combination search failed for {label}.")
            return
        print(
            f"[{label}] best weights (hist_cur, neigh_hist, neigh_fut) = {best_weight.tolist()} | MAE={best_mae:.4f}"
        )

    _evaluate(result.combo_mean_components, result.combo_targets_mean, "Mean")
    _evaluate(result.combo_std_components, result.combo_targets_std, "Std")


def select_top_entries(
    values: torch.Tensor,
    sample_ids: torch.Tensor,
    channel_ids: torch.Tensor,
    topk: int,
):
    """Identify the top-k entries and return their metadata.

    Args:
        values: Flattened tensor of scores.
        sample_ids: Tensor mapping each score to a dataset index.
        channel_ids: Tensor mapping each score to a channel id.
        topk: Maximum number of entries to return.

    Returns:
        List of tuples (value, sample_idx, channel_idx).
    """
    if values.numel() == 0:
        return []
    k = min(topk, values.numel())
    top_vals, top_indices = torch.topk(values, k=k)
    return [
        (
            float(top_vals[i].item()),
            int(sample_ids[top_indices[i]].item()),
            int(channel_ids[top_indices[i]].item()),
        )
        for i in range(k)
    ]


def fetch_sequences(
    data_set,
    sample_index: int,
    pred_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve history and future sequences for a dataset entry.

    Args:
        data_set: Dataset object returned by data_provider.
        sample_index: Integer index of the desired sample.
        pred_len: Prediction horizon used to slice the future portion.

    Returns:
        Tuple of (history np.ndarray, future np.ndarray).
    """
    _, seq_x, seq_y, _, _ = data_set[sample_index]
    seq_x = np.asarray(seq_x)
    seq_y = np.asarray(seq_y)
    history = seq_x
    future = seq_y[-pred_len:, :]
    return history, future


def plot_history_future(
    example_dir: str,
    metric_name: str,
    rank: int,
    sample_index: int,
    channel_index: int,
    diff_value: float,
    data_set,
    pred_len: int,
) -> None:
    """Save a plot overlaying history and future for a selected channel.

    Args:
        example_dir: Directory where the PNG will be saved.
        metric_name: Label indicating which metric produced the ranking.
        rank: Rank order (1-based) for filename/title context.
        sample_index: Dataset sample id to render.
        channel_index: Channel id to render.
        diff_value: Numeric gap displayed in the title.
        data_set: Dataset object to fetch raw sequences.
        pred_len: Prediction horizon; used to slice the future window.
    """
    history, future = fetch_sequences(data_set, sample_index, pred_len)
    hist_channel = history[:, channel_index]
    fut_channel = future[:, channel_index]

    x_hist = np.arange(len(hist_channel))
    x_fut = np.arange(len(hist_channel), len(hist_channel) + len(fut_channel))

    plt.figure(figsize=(10, 4))
    plt.plot(x_hist, hist_channel, label="History", color="#4C72B0", linewidth=2)
    plt.plot(x_fut, fut_channel, label="Future", color="#DD8452", linewidth=2)
    plt.axvline(len(hist_channel) - 0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
    plt.title(
        f"{metric_name} Top {rank} | Sample {sample_index} | Channel {channel_index} | Gap {diff_value:.4f}"
    )
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()

    filename = f"{metric_name.lower()}_top{rank}_sample{sample_index}_ch{channel_index}.png"
    path = os.path.join(example_dir, filename)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved {metric_name} example (rank {rank}) to: {path}")


def export_top_examples(
    result: AnalysisResult,
    config: AnalysisConfig,
    data_set,
    data_args: edict,
) -> None:
    """Generate per-channel plots for the largest mean/std gaps.

    Args:
        result: AnalysisResult providing scores and ids.
        config: AnalysisConfig with output settings.
        data_set: Dataset to retrieve raw sequences.
        data_args: Data config for horizon metadata.
    """
    example_dir = os.path.join(config.plots_dir, "top_examples")
    os.makedirs(example_dir, exist_ok=True)
    mean_gap_flat = result.mean_gap.reshape(-1)
    std_gap_flat = result.std_gap.reshape(-1)

    top_mean_examples = select_top_entries(
        mean_gap_flat,
        result.sample_ids,
        result.channel_ids,
        config.top_k,
    )
    top_std_examples = select_top_entries(
        std_gap_flat,
        result.sample_ids,
        result.channel_ids,
        config.top_k,
    )

    for rank, (value, sample_idx, channel_idx) in enumerate(top_mean_examples, start=1):
        plot_history_future(
            example_dir,
            "MeanGap",
            rank,
            sample_idx,
            channel_idx,
            value,
            data_set,
            data_args.pred_len,
        )

    for rank, (value, sample_idx, channel_idx) in enumerate(top_std_examples, start=1):
        plot_history_future(
            example_dir,
            "StdGap",
            rank,
            sample_idx,
            channel_idx,
            value,
            data_set,
            data_args.pred_len,
        )


def main() -> None:
    """Orchestrate configuration, analysis, plotting, and example exports."""
    config = AnalysisConfig()
    data_args = build_data_args()
    data_set, data_loader = data_provider(data_args, config.data_split)
    neighbor_lookup = _load_neighbor_lookup(config.neighbor_results_dir, config.data_split)
    result = analyze_data(data_loader, data_args, neighbor_lookup)
    report_statistics(result)
    generate_distribution_plots(result, config)
    export_top_examples(result, config, data_set, data_args)
    search_statistic_combinations(result)


if __name__ == "__main__":
    main()

