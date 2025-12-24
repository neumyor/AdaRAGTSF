import sys
import os
from typing import Dict, Optional
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)


DATA_SPLIT = "test"
NEIGHBOR_RESULTS_DIR = "/home/wangjing/RAFLib/logs/ConcatRA/long_term_forecast_09-12-54_ConcatRA_custom_weather_192_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0/results"


import torch
import numpy as np
import matplotlib.pyplot as plt
from easydict import EasyDict as edict
from data_provider.data_factory import data_provider


data_args = edict({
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
})

data_set, data_loader = data_provider(data_args, DATA_SPLIT)


def _load_neighbor_lookup(folder: str, split: str) -> Dict[int, Dict[str, np.ndarray]]:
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
    if arr is None:
        return None
    tensor = np.asarray(arr)
    if tensor.ndim >= 3:
        tensor = tensor[0]
    return tensor


def _align_sequence_shape(tensor: np.ndarray, expected_len: int, channels: int) -> Optional[torch.Tensor]:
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


neighbor_lookup = _load_neighbor_lookup(NEIGHBOR_RESULTS_DIR, DATA_SPLIT)

def summarize_tensor(name: str, tensor: torch.Tensor) -> None:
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


all_mean_diffs = []
all_std_diffs = []
all_hist_means = []
all_hist_stds = []
all_fut_means = []
all_fut_stds = []
all_sample_ids = []
all_channel_ids = []
neighbor_mean_diffs = []
neighbor_std_diffs = []
neighbor_true_mean_vals = []
neighbor_pred_mean_vals = []
neighbor_true_std_vals = []
neighbor_pred_std_vals = []

with torch.no_grad():
    for batch_idx, batch_x, batch_y, _, _ in data_loader:
        batch_x = torch.as_tensor(batch_x, dtype=torch.float32)
        batch_y = torch.as_tensor(batch_y, dtype=torch.float32)
        batch_idx = torch.as_tensor(batch_idx, dtype=torch.long)

        fut_seq = batch_y[:, -data_args.pred_len :, :]

        # split multi-channel sample into per-channel single samples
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
        channel_idx_mat = torch.arange(batch_x.shape[-1], dtype=torch.long, device=batch_x.device).unsqueeze(0).expand(batch_x.shape[0], -1)
        all_sample_ids.append(sample_idx_mat.clone())
        all_channel_ids.append(channel_idx_mat.clone())

        if neighbor_lookup:
            for sample_pos in range(batch_x.shape[0]):
                dataset_idx = int(batch_idx[sample_pos].item())
                neighbor_entry = neighbor_lookup.get(dataset_idx)
                if not neighbor_entry:
                    continue
                fut_neighbor_raw = _select_primary_neighbor(neighbor_entry.get("fut"))
                if fut_neighbor_raw is None:
                    continue
                fut_neighbor_tensor = _align_sequence_shape(
                    fut_neighbor_raw,
                    expected_len=data_args.pred_len,
                    channels=batch_x.shape[2],
                )
                if fut_neighbor_tensor is None:
                    continue
                fut_neighbor_tensor = fut_neighbor_tensor.to(fut_seq.device)
                true_future = fut_seq[sample_pos]
                neighbor_mean = fut_neighbor_tensor.mean(dim=0)
                neighbor_std = fut_neighbor_tensor.std(dim=0, unbiased=False)
                true_mean = true_future.mean(dim=0)
                true_std = true_future.std(dim=0, unbiased=False)
                neighbor_mean_diffs.append((neighbor_mean - true_mean).abs())
                neighbor_std_diffs.append((neighbor_std - true_std).abs())
                neighbor_true_mean_vals.append(true_mean)
                neighbor_pred_mean_vals.append(neighbor_mean)
                neighbor_true_std_vals.append(true_std)
                neighbor_pred_std_vals.append(neighbor_std)

mean_gap = torch.cat(all_mean_diffs, dim=0)
std_gap = torch.cat(all_std_diffs, dim=0)
hist_mean_flat = torch.cat(all_hist_means, dim=0)
fut_mean_flat = torch.cat(all_fut_means, dim=0)
hist_std_flat = torch.cat(all_hist_stds, dim=0)
fut_std_flat = torch.cat(all_fut_stds, dim=0)
sample_ids_flat = torch.cat(all_sample_ids, dim=0).reshape(-1)
channel_ids_flat = torch.cat(all_channel_ids, dim=0).reshape(-1)

mean_gap_flat = mean_gap.reshape(-1)
std_gap_flat = std_gap.reshape(-1)

neighbor_mean_gap = torch.cat(neighbor_mean_diffs, dim=0) if neighbor_mean_diffs else None
neighbor_std_gap = torch.cat(neighbor_std_diffs, dim=0) if neighbor_std_diffs else None
neighbor_true_mean_flat = torch.cat(neighbor_true_mean_vals, dim=0) if neighbor_true_mean_vals else None
neighbor_pred_mean_flat = torch.cat(neighbor_pred_mean_vals, dim=0) if neighbor_pred_mean_vals else None
neighbor_true_std_flat = torch.cat(neighbor_true_std_vals, dim=0) if neighbor_true_std_vals else None
neighbor_pred_std_flat = torch.cat(neighbor_pred_std_vals, dim=0) if neighbor_pred_std_vals else None

summarize_tensor("Mean gap (|future - history|)", mean_gap)
summarize_tensor("Std gap (|future - history|)", std_gap)
if neighbor_mean_gap is not None:
    summarize_tensor("Neighbor mean gap (|neighbor future - true future|)", neighbor_mean_gap)
if neighbor_std_gap is not None:
    summarize_tensor("Neighbor std gap (|neighbor future - true future|)", neighbor_std_gap)

plots_dir = os.path.join(PROJECT_ROOT, "analysis_plots_weather")
os.makedirs(plots_dir, exist_ok=True)
top_examples_dir = os.path.join(plots_dir, "top_examples")
os.makedirs(top_examples_dir, exist_ok=True)

mean_gap_np = mean_gap.cpu().numpy().reshape(-1)
std_gap_np = std_gap.cpu().numpy().reshape(-1)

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
hist_path = os.path.join(plots_dir, "hist_vs_std_gap.png")
fig.savefig(hist_path, dpi=200)
plt.close(fig)

fig_scatter, axes_scatter = plt.subplots(1, 2, figsize=(12, 5))
hist_mean_np = hist_mean_flat.cpu().numpy().reshape(-1)
fut_mean_np = fut_mean_flat.cpu().numpy().reshape(-1)
hist_std_np = hist_std_flat.cpu().numpy().reshape(-1)
fut_std_np = fut_std_flat.cpu().numpy().reshape(-1)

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
scatter_path = os.path.join(plots_dir, "scatter_mean_std.png")
fig_scatter.savefig(scatter_path, dpi=200)
plt.close(fig_scatter)

print("Saved histogram plot to:", hist_path)
print("Saved scatter plot to:", scatter_path)

if neighbor_mean_gap is not None and neighbor_std_gap is not None:
    neighbor_mean_np = neighbor_mean_gap.cpu().numpy().reshape(-1)
    neighbor_std_np = neighbor_std_gap.cpu().numpy().reshape(-1)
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
    neighbor_hist_path = os.path.join(plots_dir, "neighbor_hist_vs_std_gap.png")
    fig_neighbor.savefig(neighbor_hist_path, dpi=200)
    plt.close(fig_neighbor)

    if (
        neighbor_true_mean_flat is not None
        and neighbor_pred_mean_flat is not None
        and neighbor_true_std_flat is not None
        and neighbor_pred_std_flat is not None
    ):
        fig_neighbor_scatter, axes_neighbor_scatter = plt.subplots(1, 2, figsize=(12, 5))
        true_mean_np = neighbor_true_mean_flat.cpu().numpy().reshape(-1)
        pred_mean_np = neighbor_pred_mean_flat.cpu().numpy().reshape(-1)
        true_std_np = neighbor_true_std_flat.cpu().numpy().reshape(-1)
        pred_std_np = neighbor_pred_std_flat.cpu().numpy().reshape(-1)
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
        neighbor_scatter_path = os.path.join(plots_dir, "neighbor_scatter_mean_std.png")
        fig_neighbor_scatter.savefig(neighbor_scatter_path, dpi=200)
        plt.close(fig_neighbor_scatter)
        print("Saved neighbor histogram plot to:", neighbor_hist_path)
        print("Saved neighbor scatter plot to:", neighbor_scatter_path)
    else:
        print("Neighbor statistics present but insufficient for scatter plotting.")


def select_top_entries(values: torch.Tensor, topk: int):
    if values.numel() == 0:
        return []
    k = min(topk, values.numel())
    top_vals, top_indices = torch.topk(values, k=k)
    return [(float(top_vals[i].item()), int(sample_ids_flat[top_indices[i]].item()), int(channel_ids_flat[top_indices[i]].item())) for i in range(k)]


def fetch_sequences(sample_index: int):
    _, seq_x, seq_y, _, _ = data_set[sample_index]
    seq_x = np.asarray(seq_x)
    seq_y = np.asarray(seq_y)
    history = seq_x
    future = seq_y[-data_args.pred_len :, :]
    return history, future


def plot_history_future(example_dir: str, metric_name: str, rank: int, sample_index: int, channel_index: int, diff_value: float):
    history, future = fetch_sequences(sample_index)
    hist_channel = history[:, channel_index]
    fut_channel = future[:, channel_index]

    x_hist = np.arange(len(hist_channel))
    x_fut = np.arange(len(hist_channel), len(hist_channel) + len(fut_channel))

    plt.figure(figsize=(10, 4))
    plt.plot(x_hist, hist_channel, label="History", color="#4C72B0", linewidth=2)
    plt.plot(x_fut, fut_channel, label="Future", color="#DD8452", linewidth=2)
    plt.axvline(len(hist_channel) - 0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
    plt.title(f"{metric_name} Top {rank} | Sample {sample_index} | Channel {channel_index} | Gap {diff_value:.4f}")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()

    filename = f"{metric_name.lower()}_top{rank}_sample{sample_index}_ch{channel_index}.png"
    path = os.path.join(example_dir, filename)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved {metric_name} example (rank {rank}) to: {path}")


top_mean_examples = select_top_entries(mean_gap_flat, topk=3)
top_std_examples = select_top_entries(std_gap_flat, topk=3)

for rank, (value, sample_idx, channel_idx) in enumerate(top_mean_examples, start=1):
    plot_history_future(top_examples_dir, "MeanGap", rank, sample_idx, channel_idx, value)

for rank, (value, sample_idx, channel_idx) in enumerate(top_std_examples, start=1):
    plot_history_future(top_examples_dir, "StdGap", rank, sample_idx, channel_idx, value)

