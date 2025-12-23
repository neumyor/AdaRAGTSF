#!/usr/bin/env python3
"""Sample-level comparison script for two forecasting experiment folders."""
import argparse
import csv
import os
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
import numpy as np

matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt  # noqa: E402  (import after backend selection)

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider

TSNE_SAMPLE_LIMIT = 20000


def _normalize_split_name(split: str) -> str:
    mapping = {
        'train': 'train',
        'training': 'train',
        'val': 'val',
        'valid': 'val',
        'validation': 'val',
        'test': 'test',
        'testing': 'test',
    }
    key = split.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported split '{split}'. Use train/val/test.")
    return mapping[key]


def _build_dataset_args(cli_args: argparse.Namespace) -> SimpleNamespace:
    needed = [
        'data', 'root_path', 'data_path', 'features', 'target', 'freq',
        'seq_len', 'label_len', 'pred_len', 'batch_size', 'num_workers',
        'channel_limit', 'augmentation_ratio', 'embed'
    ]
    payload = {name: getattr(cli_args, name) for name in needed}
    return SimpleNamespace(**payload)


def _maybe_load_array(path: str) -> Optional[np.ndarray]:
    if os.path.isfile(path):
        return np.load(path, allow_pickle=False)
    return None


def _load_experiment_outputs(exp_dir: str, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    result_dir = os.path.join(exp_dir, 'results')
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f"Missing results directory at {result_dir}")
    prefix = split
    pred_path = os.path.join(result_dir, f'{prefix}_pred.npy')
    true_path = os.path.join(result_dir, f'{prefix}_true.npy')
    idx_path = os.path.join(result_dir, f'{prefix}_indices.npy')
    try:
        preds = np.load(pred_path)
        trues = np.load(true_path)
        indices = np.load(idx_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Expected files {prefix}_pred.npy/_true.npy/_indices.npy inside {result_dir}") from exc
    if len(preds) != len(trues) or len(preds) != len(indices):
        raise ValueError(f"Shape mismatch inside {result_dir}: preds {preds.shape}, trues {trues.shape}, indices {indices.shape}")
    neighbor_hist = _maybe_load_array(os.path.join(result_dir, f'{prefix}_neighbor_hist.npy'))
    neighbor_fut = _maybe_load_array(os.path.join(result_dir, f'{prefix}_neighbor_fut.npy'))
    for name, arr in (('neighbor_hist', neighbor_hist), ('neighbor_fut', neighbor_fut)):
        if arr is not None and len(arr) != len(preds):
            raise ValueError(f"{name} length mismatch inside {result_dir}: {arr.shape} vs preds {preds.shape}")
    return preds, trues, indices.reshape(-1), neighbor_hist, neighbor_fut


def _build_lookup(
    preds: np.ndarray,
    trues: np.ndarray,
    indices: np.ndarray,
    neighbor_hist: Optional[np.ndarray] = None,
    neighbor_fut: Optional[np.ndarray] = None,
) -> Dict[int, SimpleNamespace]:
    lookup: Dict[int, SimpleNamespace] = {}
    for pos, (idx, pred, true) in enumerate(zip(indices.tolist(), preds, trues)):
        if idx in lookup:
            raise ValueError(f"Duplicate dataset index {idx} detected in predictions. Ensure loaders do not repeat samples.")
        entry = SimpleNamespace(pred=pred, true=true)
        if neighbor_hist is not None:
            entry.neighbor_hist = neighbor_hist[pos]
        if neighbor_fut is not None:
            entry.neighbor_fut = neighbor_fut[pos]
        lookup[int(idx)] = entry
    return lookup


def _align_samples(
    lookup_a: Dict[int, SimpleNamespace],
    lookup_b: Dict[int, SimpleNamespace],
) -> Tuple[
    List[int],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[Optional[np.ndarray]],
    List[Optional[np.ndarray]],
    List[Optional[np.ndarray]],
    List[Optional[np.ndarray]],
]:
    shared_indices = sorted(set(lookup_a.keys()) & set(lookup_b.keys()))
    if not shared_indices:
        raise ValueError('Two experiments have no overlapping dataset indices; cannot compare.')
    preds_a, preds_b, trues = [], [], []
    neighbor_hist_a, neighbor_hist_b = [], []
    neighbor_fut_a, neighbor_fut_b = [], []
    for idx in shared_indices:
        entry_a = lookup_a[idx]
        entry_b = lookup_b[idx]
        pred_a, true_a = entry_a.pred, entry_a.true
        pred_b, true_b = entry_b.pred, entry_b.true
        if not np.allclose(true_a, true_b, atol=1e-6):
            raise ValueError(f"Mismatch in ground truth for dataset index {idx} across experiments.")
        preds_a.append(pred_a)
        preds_b.append(pred_b)
        trues.append(true_a)
        neighbor_hist_a.append(getattr(entry_a, 'neighbor_hist', None))
        neighbor_hist_b.append(getattr(entry_b, 'neighbor_hist', None))
        neighbor_fut_a.append(getattr(entry_a, 'neighbor_fut', None))
        neighbor_fut_b.append(getattr(entry_b, 'neighbor_fut', None))

    def _materialize(neighbor_list: List[Optional[np.ndarray]]) -> Optional[List[Optional[np.ndarray]]]:
        return neighbor_list if any(item is not None for item in neighbor_list) else None

    return (
        shared_indices,
        np.stack(preds_a),
        np.stack(preds_b),
        np.stack(trues),
        _materialize(neighbor_hist_a),
        _materialize(neighbor_fut_a),
        _materialize(neighbor_hist_b),
        _materialize(neighbor_fut_b),
    )


def _mse_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    diff = pred - true
    if diff.ndim == 3:
        return np.mean(np.square(diff), axis=(1, 2))
    if diff.ndim == 2:
        return np.mean(np.square(diff), axis=1)
    raise ValueError(f"Unexpected tensor rank for mse: {diff.shape}")


def _mae_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    diff = np.abs(pred - true)
    if diff.ndim == 3:
        return np.mean(diff, axis=(1, 2))
    if diff.ndim == 2:
        return np.mean(diff, axis=1)
    raise ValueError(f"Unexpected tensor rank for mae: {diff.shape}")


def _mse_per_sample_per_channel(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    diff = pred - true
    if diff.ndim == 3:
        return np.mean(np.square(diff), axis=1)  # shape (samples, channels)
    if diff.ndim == 2:
        return np.square(diff)  # already sample-by-channel
    raise ValueError(f"Unexpected tensor rank for channel mse: {diff.shape}")


def _summarize_channel_advantage(channel_advantages: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if channel_advantages.ndim != 2:
        raise ValueError(f"Channel advantages must be 2D (samples, channels); got {channel_advantages.shape}")
    if channel_advantages.size == 0:
        return np.array([]), np.array([])
    mean_adv = np.mean(channel_advantages, axis=0)
    ratio = np.mean(channel_advantages > 0, axis=0)
    return mean_adv, ratio


def _plot_channel_advantage_histograms(
    folder: str,
    model_label: str,
    mean_advantage: np.ndarray,
    advantage_ratio: np.ndarray,
    filename: str = 'channel_advantage_summary.png',
) -> None:
    if mean_advantage.size == 0 or advantage_ratio.size == 0:
        return
    channel_count = mean_advantage.shape[0]
    if channel_count == 0:
        return
    channel_indices = np.arange(channel_count)
    order_by_adv = np.argsort(mean_advantage)[::-1]
    order_by_ratio = np.argsort(advantage_ratio)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(np.arange(channel_count), mean_advantage[order_by_adv], color='tab:green')
    axes[0].set_xticks(np.arange(channel_count))
    axes[0].set_xticklabels(channel_indices[order_by_adv], rotation=45, ha='right')
    axes[0].set_xlabel('Channel idx')
    axes[0].set_ylabel('MSE advantage')
    axes[0].set_title(f'{model_label} | MSE advantage (sorted)')

    axes[1].bar(np.arange(channel_count), advantage_ratio[order_by_ratio], color='tab:blue')
    axes[1].set_xticks(np.arange(channel_count))
    axes[1].set_xticklabels(channel_indices[order_by_ratio], rotation=45, ha='right')
    axes[1].set_xlabel('Channel idx')
    axes[1].set_ylabel('Advantage sample ratio')
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title(f'{model_label} | Advantage ratio (sorted)')

    fig.suptitle(f'{model_label} | Channel advantage overview')
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    os.makedirs(folder, exist_ok=True)
    output_path = os.path.join(folder, filename)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _extract_feature(arr: np.ndarray, feat_idx: int) -> np.ndarray:
    if arr.ndim == 1:
        return arr
    idx = feat_idx
    if idx < 0:
        idx = arr.shape[-1] + idx
    idx = max(0, min(arr.shape[-1] - 1, idx))
    return arr[..., idx]


def _fetch_input_sequence(dataset, dataset_idx: int, feature_index: int) -> np.ndarray:
    _, seq_x, _, _, _ = dataset[dataset_idx]
    seq_x = np.asarray(seq_x)
    # Keep input in scaled space to match npy outputs (which are scaled unless inverse=True)
    return _extract_feature(seq_x, feature_index)


def _prepare_neighbor_sequences(
    neighbor_container: Optional[List[Optional[np.ndarray]]],
    sample_position: int,
    feature_index: int,
    limit: int,
) -> List[np.ndarray]:
    if neighbor_container is None:
        return []
    if sample_position >= len(neighbor_container):
        return []
    block = neighbor_container[sample_position]
    if block is None:
        return []
    arr = np.asarray(block)
    if arr.size == 0:
        return []
    arr = _extract_feature(arr, feature_index)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    total = arr.shape[0]
    keep = total if limit <= 0 else min(limit, total)
    return [np.asarray(arr[i]).astype(float) for i in range(keep)]


def _compute_neighbor_metrics(sequences: List[np.ndarray], ground_truth: np.ndarray) -> Tuple[float, float]:
    if not sequences or ground_truth is None:
        return float('nan'), float('nan')
    errors_mse = []
    errors_mae = []
    for seq in sequences:
        if len(seq) != len(ground_truth):
            continue
        diff = seq - ground_truth
        errors_mse.append(float(np.mean(np.square(diff))))
        errors_mae.append(float(np.mean(np.abs(diff))))
    if errors_mse:
        return float(np.mean(errors_mse)), float(np.mean(errors_mae))
    return float('nan'), float('nan')


def _compute_neighbor_error_arrays(
    neighbor_container: Optional[List[Optional[np.ndarray]]],
    trues: np.ndarray,
    feature_index: int,
    limit: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if neighbor_container is None:
        return None, None
    sample_count = trues.shape[0]
    mse = np.full(sample_count, np.nan, dtype=np.float64)
    mae = np.full(sample_count, np.nan, dtype=np.float64)
    for idx in range(sample_count):
        sequences = _prepare_neighbor_sequences(neighbor_container, idx, feature_index, limit)
        if not sequences:
            continue
        mse[idx], mae[idx] = _compute_neighbor_metrics(sequences, trues[idx])
    return mse, mae


def _build_full_metric_vector(
    dataset_indices: Optional[np.ndarray],
    shared_indices: np.ndarray,
    sample_values: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if dataset_indices is None or sample_values is None:
        return None
    value_map = {int(idx): float(val) for idx, val in zip(shared_indices.tolist(), sample_values.tolist())}
    full = np.array([value_map.get(int(idx), np.nan) for idx in dataset_indices], dtype=float)
    return full


def _load_difficulty_mapping(path: Optional[str]) -> Optional[Dict[int, float]]:
    if not path:
        return None
    resolved = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(resolved):
        print(f"Warning: difficulty file not found at {resolved}")
        return None
    try:
        data = np.load(resolved, allow_pickle=False)
    except Exception as exc:
        print(f"Warning: failed to load difficulty file {resolved}: {exc}")
        return None
    if data.ndim != 2 or data.shape[1] < 2:
        print(f"Warning: difficulty file {resolved} must have at least two columns (index, value)")
        return None
    indices = data[:, 0].astype(np.int64, copy=False)
    values = np.clip(data[:, 1].astype(np.float32, copy=False), 0.0, 1.0)
    mapping: Dict[int, float] = {}
    for idx, val in zip(indices.tolist(), values.tolist()):
        mapping[int(idx)] = float(val)
    print(f"Loaded {len(mapping)} difficulty entries from {resolved}")
    return mapping


def _project_difficulty_values(
    dataset_indices: Optional[np.ndarray],
    mapping: Optional[Dict[int, float]],
    default_value: float,
) -> Optional[np.ndarray]:
    if dataset_indices is None or mapping is None:
        return None
    projected = np.full(dataset_indices.shape[0], default_value, dtype=np.float32)
    for pos, idx in enumerate(dataset_indices.tolist()):
        val = mapping.get(int(idx))
        if val is not None:
            projected[pos] = float(val)
    return projected


def _compute_lof_scores(features: np.ndarray, n_neighbors: int) -> Optional[np.ndarray]:
    if features.size == 0 or features.shape[0] < 2:
        return None
    try:
        from sklearn.neighbors import LocalOutlierFactor
    except ImportError:
        print('Warning: sklearn is required for LOF computation but is not installed; skipping LOF panel.')
        return None
    sample_count = features.shape[0]
    effective_neighbors = max(2, min(n_neighbors, sample_count - 1))
    try:
        lof = LocalOutlierFactor(
            n_neighbors=effective_neighbors,
            contamination='auto',
            novelty=False,
        )
        lof.fit_predict(features)
        negative_factor = lof.negative_outlier_factor_
        raw_scores = -negative_factor  # higher = more outlier-like
        ranks = np.argsort(np.argsort(raw_scores))
        n = raw_scores.shape[0]
        if n <= 1:
            return np.zeros_like(raw_scores, dtype=np.float32)
        percentiles = ranks.astype(np.float32) / float(n - 1)
        return np.clip(percentiles, 0.0, 1.0)
    except Exception as exc:
        print(f'Warning: LOF computation failed: {exc}')
        return None


def _plot_advantage_lof_curve(
    lof_values: Optional[np.ndarray],
    advantages: Optional[np.ndarray],
    title: str,
    output_path: str,
    bins: int = 20,
) -> None:
    if lof_values is None or advantages is None:
        return
    if lof_values.size == 0 or advantages.size == 0:
        return
    if lof_values.shape[0] != advantages.shape[0]:
        return
    mask = np.isfinite(lof_values) & np.isfinite(advantages)
    if np.count_nonzero(mask) < 5:
        return
    lof = lof_values[mask]
    adv = advantages[mask]
    bins = max(3, int(bins))
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_adv = np.full(bins, np.nan, dtype=np.float32)
    counts = np.zeros(bins, dtype=np.int32)
    for idx, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        if idx == bins - 1:
            bin_mask = (lof >= start) & (lof <= end)
        else:
            bin_mask = (lof >= start) & (lof < end)
        if np.any(bin_mask):
            mean_adv[idx] = float(np.mean(adv[bin_mask]))
            counts[idx] = int(np.sum(bin_mask))
    finite_mask = np.isfinite(mean_adv)
    if not np.any(finite_mask):
        return
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(centers[finite_mask], mean_adv[finite_mask], marker='o', color='tab:blue')
    ax1.set_xlabel('LOF percentile (0 = most inlier)')
    ax1.set_ylabel('Mean ΔMSE', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_ylim(np.nanmin(mean_adv[finite_mask]) - 1e-6, np.nanmax(mean_adv[finite_mask]) + 1e-6)
    ax1.grid(alpha=0.3, linestyle='--')
    if np.any(counts > 0):
        ax2 = ax1.twinx()
        ax2.bar(centers, counts, width=1.0 / bins * 0.9, alpha=0.2, color='tab:gray')
        ax2.set_ylabel('Sample count', color='tab:gray')
        ax2.tick_params(axis='y', labelcolor='tab:gray')
    ax1.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_difficulty_lof_curve(
    difficulty_values: Optional[np.ndarray],
    lof_values: Optional[np.ndarray],
    title: str,
    output_path: str,
    bins: int = 20,
) -> None:
    if difficulty_values is None or lof_values is None:
        return
    if difficulty_values.size == 0 or lof_values.size == 0:
        return
    if difficulty_values.shape[0] != lof_values.shape[0]:
        return
    mask = np.isfinite(difficulty_values) & np.isfinite(lof_values)
    if np.count_nonzero(mask) < 5:
        return
    diff = difficulty_values[mask]
    lof = lof_values[mask]
    bins = max(3, int(bins))
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_diff = np.full(bins, np.nan, dtype=np.float32)
    counts = np.zeros(bins, dtype=np.int32)
    for idx, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        if idx == bins - 1:
            bin_mask = (lof >= start) & (lof <= end)
        else:
            bin_mask = (lof >= start) & (lof < end)
        if np.any(bin_mask):
            mean_diff[idx] = float(np.mean(diff[bin_mask]))
            counts[idx] = int(np.sum(bin_mask))
    finite_mask = np.isfinite(mean_diff)
    if not np.any(finite_mask):
        return
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(centers[finite_mask], mean_diff[finite_mask], marker='o', color='tab:purple')
    ax1.set_xlabel('LOF percentile (0 = most inlier)')
    ax1.set_ylabel('Mean difficulty', color='tab:purple')
    ax1.tick_params(axis='y', labelcolor='tab:purple')
    ax1.grid(alpha=0.3, linestyle='--')
    if np.any(counts > 0):
        ax2 = ax1.twinx()
        ax2.bar(centers, counts, width=1.0 / bins * 0.9, alpha=0.2, color='tab:gray')
        ax2.set_ylabel('Sample count', color='tab:gray')
        ax2.tick_params(axis='y', labelcolor='tab:gray')
    ax1.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _format_delta_mean(values: Optional[np.ndarray]) -> str:
    if values is None or values.size == 0:
        return 'mean=nan'
    finite_vals = values[np.isfinite(values)]
    if finite_vals.size == 0:
        return 'mean=nan'
    return f"mean={np.mean(finite_vals):.4f}"


def _collect_tsne_vectors(
    dataset,
    sample_limit: int,
    seed: int,
    feature_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    inputs: List[np.ndarray] = []
    combined: List[np.ndarray] = []
    indices: List[int] = []
    total = len(dataset)
    if total == 0:
        raise ValueError('Dataset is empty; cannot build t-SNE inputs.')
    limit = max(1, sample_limit)
    if total <= limit:
        sample_positions = np.arange(total, dtype=int)
    else:
        rng = np.random.default_rng(seed)
        sample_positions = rng.choice(total, size=limit, replace=False)
    for pos in sample_positions:
        dataset_idx, seq_x, seq_y, _, _ = dataset[int(pos)]
        seq_x = np.asarray(seq_x, dtype=np.float32)
        seq_y = np.asarray(seq_y, dtype=np.float32)
        if feature_index is None:
            inputs.append(seq_x.reshape(-1))
            combined.append(np.concatenate([seq_x.reshape(-1), seq_y.reshape(-1)], axis=0))
        else:
            in_feat = _extract_feature(seq_x, feature_index).reshape(-1)
            out_feat = _extract_feature(seq_y, feature_index).reshape(-1)
            inputs.append(in_feat)
            combined.append(np.concatenate([in_feat, out_feat], axis=0))
        indices.append(int(dataset_idx))
    input_arr = np.stack(inputs)
    combined_arr = np.stack(combined)
    return input_arr, combined_arr, np.asarray(indices, dtype=np.int64)


def _resolve_tsne_perplexity(requested: float, sample_count: int) -> float:
    if sample_count < 2:
        raise ValueError('Need at least two samples for t-SNE')
    max_valid = max(2.0, sample_count - 1.0)
    adjusted = min(requested, max_valid - 1e-6)
    return max(2.0, adjusted)


def _fit_tsne_embedding(features: np.ndarray, perplexity: float, iterations: int, seed: int) -> np.ndarray:
    from sklearn.manifold import TSNE  # local import to avoid global dependency at import time

    eff_perp = _resolve_tsne_perplexity(perplexity, features.shape[0])
    tsne = TSNE(
        n_iter_without_progress=iterations,
        n_components=2,
        perplexity=eff_perp,
        random_state=seed,
        init='pca',
        learning_rate='auto',
    )
    return tsne.fit_transform(features)


def _build_tsne_cache(
    dataset,
    dataset_label: str,
    split: str,
    perplexity: float,
    iterations: int,
    seed: int,
    feature_index: Optional[int] = None,
    lof_neighbors: int = 20,
) -> Optional[Dict[str, np.ndarray]]:
    try:
        inputs, combined, indices = _collect_tsne_vectors(dataset, TSNE_SAMPLE_LIMIT, seed, feature_index=feature_index)
    except Exception as exc:
        print(f"Warning: unable to collect sequences for t-SNE: {exc}")
        return None
    lof_scores = _compute_lof_scores(combined, lof_neighbors)
    try:
        input_emb = _fit_tsne_embedding(inputs, perplexity, iterations, seed)
        combined_emb = _fit_tsne_embedding(combined, perplexity, iterations, seed)
    except Exception as exc:
        print(f"Warning: t-SNE fitting failed: {exc}")
        return None
    return {
        'input_embedding': input_emb,
        'combined_embedding': combined_emb,
        'dataset_indices': indices,
        'dataset_label': dataset_label,
        'split': split,
        'lof_values': lof_scores,
    }


def _render_tsne_figure(
    input_embedding: np.ndarray,
    combined_embedding: np.ndarray,
    mse_values: np.ndarray,
    advantage_values: np.ndarray,
    titles: Tuple[str, str, str, str],
    output_path: str,
) -> None:
    if input_embedding.size == 0 or combined_embedding.size == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    panels = [
        (axes[0][0], input_embedding, mse_values, titles[0], 'viridis', 'MSE'),
        (axes[0][1], input_embedding, advantage_values, titles[1], 'coolwarm', 'ΔMSE'),
        (axes[1][0], combined_embedding, mse_values, titles[2], 'viridis', 'MSE'),
        (axes[1][1], combined_embedding, advantage_values, titles[3], 'coolwarm', 'ΔMSE'),
    ]

    for ax, embedding, values, subtitle, cmap, bar_label in panels:
        if values is None or values.size == 0:
            ax.set_visible(False)
            continue
        finite_vals = values[np.isfinite(values)]
        if finite_vals.size == 0:
            ax.set_visible(False)
            continue
        vmin = float(finite_vals.min())
        vmax = float(finite_vals.max())
        if vmin == vmax:
            vmax = vmin + 1.0
        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=values,
            cmap=cmap,
            s=12,
            linewidths=0,
            alpha=0.85,
            vmin=vmin,
            vmax=vmax,
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label(bar_label)
        ax.set_title(subtitle)
        ax.set_xlabel('TSNE-1')
        ax.set_ylabel('TSNE-2')

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def _render_tsne_highlight_figure(
    input_embedding: np.ndarray,
    combined_embedding: np.ndarray,
    dataset_indices: np.ndarray,
    values: Optional[np.ndarray],
    highlight_ids: Sequence[int],
    title_prefix: str,
    output_path: str,
    difficulty_values: Optional[np.ndarray] = None,
    lof_values: Optional[np.ndarray] = None,
) -> None:
    if input_embedding.size == 0 or combined_embedding.size == 0:
        return
    if values is None or values.size == 0:
        return
    if dataset_indices.size == 0 or dataset_indices.shape[0] != input_embedding.shape[0]:
        return
    unique_highlights: List[int] = []
    for hid in highlight_ids:
        hid_int = int(hid)
        if hid_int not in unique_highlights:
            unique_highlights.append(hid_int)
    if not unique_highlights:
        return
    lookup = {int(idx): pos for pos, idx in enumerate(dataset_indices.tolist())}
    missing = [hid for hid in unique_highlights if hid not in lookup]
    if len(missing) == len(unique_highlights):
        print('Warning: highlighted samples absent from t-SNE subset; skipping highlight plot.')
        return
    if missing:
        print(f"Warning: {len(missing)} highlighted samples absent from t-SNE subset: {missing[:5]}")
    difficulty_payload = None
    if difficulty_values is not None:
        finite = difficulty_values[np.isfinite(difficulty_values)]
        if finite.size > 0:
            difficulty_payload = difficulty_values
    lof_payload = None
    if lof_values is not None:
        finite = lof_values[np.isfinite(lof_values)]
        if finite.size > 0:
            lof_payload = lof_values
    panel_specs: List[Tuple[str, np.ndarray, np.ndarray, str, str]] = [
        (f"{title_prefix} | Inputs", input_embedding, values, 'coolwarm', 'ΔMSE'),
        (f"{title_prefix} | Input+Output", combined_embedding, values, 'coolwarm', 'ΔMSE'),
    ]
    if difficulty_payload is not None:
        panel_specs.append((f"{title_prefix} | Difficulty", input_embedding, difficulty_payload, 'plasma', 'Difficulty'))
    if lof_payload is not None:
        panel_specs.append((f"{title_prefix} | Local Outlier Factor", input_embedding, lof_payload, 'magma', 'LOF'))
    cols = len(panel_specs)
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols + 1, 5))
    if cols == 1:
        axes = [axes]
    for ax, (subtitle, embedding, color_values, cmap, bar_label) in zip(axes, panel_specs):
        finite_vals = color_values[np.isfinite(color_values)]
        if finite_vals.size == 0:
            ax.set_visible(False)
            continue
        vmin = float(finite_vals.min())
        vmax = float(finite_vals.max())
        if vmin == vmax:
            vmax = vmin + 1.0
        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=color_values,
            cmap=cmap,
            s=12,
            linewidths=0,
            alpha=0.65,
            vmin=vmin,
            vmax=vmax,
        )
        fig.colorbar(scatter, ax=ax, label=bar_label)
        ax.set_title(subtitle)
        ax.set_xlabel('TSNE-1')
        ax.set_ylabel('TSNE-2')
        # Highlight top-k points and annotate; for difficulty panel, add legend entry with mean difficulty
        highlight_positions = [lookup.get(hid) for hid in unique_highlights if lookup.get(hid) is not None]
        if highlight_positions:
            xs = embedding[highlight_positions, 0]
            ys = embedding[highlight_positions, 1]
            ax.scatter(
                xs,
                ys,
                s=70,
                facecolors='none',
                edgecolors='black',
                linewidths=1.5,
                zorder=3,
                label=None,
            )
            for hid in unique_highlights:
                pos = lookup.get(hid)
                if pos is None:
                    continue
                x, y = embedding[pos]
                ax.annotate(
                    str(hid),
                    (x, y),
                    textcoords='offset points',
                    xytext=(6, 4),
                    fontsize=7,
                    color='black',
                    weight='bold',
                    bbox={'boxstyle': 'round,pad=0.15', 'fc': 'white', 'ec': 'none', 'alpha': 0.7},
                )
        # If this panel represents difficulty, compute and show mean difficulty of highlighted samples in legend
        if bar_label.lower().startswith('difficulty') and highlight_positions:
            try:
                vals = np.asarray(color_values)[highlight_positions]
                vals = vals[np.isfinite(vals)]
                if vals.size > 0:
                    mean_diff = float(np.mean(vals))
                    proxy = ax.scatter([], [], s=70, facecolors='none', edgecolors='black', linewidths=1.5)
                    ax.legend([proxy], [f'Top-{len(highlight_positions)} mean difficulty={mean_diff:.3f}'], loc='upper right', fontsize=8)
            except Exception:
                pass
        if bar_label.lower().startswith('lof') and highlight_positions:
            try:
                vals = np.asarray(color_values)[highlight_positions]
                vals = vals[np.isfinite(vals)]
                if vals.size > 0:
                    mean_lof = float(np.mean(vals))
                    proxy = ax.scatter([], [], s=70, facecolors='none', edgecolors='black', linewidths=1.5)
                    ax.legend([proxy], [f'Top-{len(highlight_positions)} mean LOF={mean_lof:.3f}'], loc='upper right', fontsize=8)
            except Exception:
                pass
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def _maybe_save_tsne_plots(
    tsne_cache: Optional[Dict[str, np.ndarray]],
    full_mse: Optional[np.ndarray],
    full_advantages: Optional[np.ndarray],
    folder: str,
    suffix: str,
    highlight_ids: Optional[Sequence[int]] = None,
    highlight_label: str = '',
    difficulty_values: Optional[np.ndarray] = None,
    lof_values: Optional[np.ndarray] = None,
) -> None:
    if not tsne_cache or full_mse is None or full_advantages is None:
        return
    dataset_label = tsne_cache['dataset_label']
    split = tsne_cache['split']
    delta_mean_str = _format_delta_mean(full_advantages)
    titles = (
        f"{dataset_label} | {split} | Inputs | MSE",
        f"{dataset_label} | {split} | Inputs | ΔMSE ({delta_mean_str})",
        f"{dataset_label} | {split} | Input+Output | MSE",
        f"{dataset_label} | {split} | Input+Output | ΔMSE ({delta_mean_str})",
    )
    output_path = os.path.join(folder, f'{suffix}_tsne.png')
    _render_tsne_figure(
        tsne_cache['input_embedding'],
        tsne_cache['combined_embedding'],
        full_mse,
        full_advantages,
        titles,
        output_path,
    )
    if highlight_ids:
        highlight_path = os.path.join(folder, f'{suffix}_tsne_highlight.png')
        base_label = f"{dataset_label} | {split} | {highlight_label}" if highlight_label else f"{dataset_label} | {split}"
        highlight_title = f"{base_label} | {delta_mean_str}"
        _render_tsne_highlight_figure(
            tsne_cache['input_embedding'],
            tsne_cache['combined_embedding'],
            tsne_cache['dataset_indices'],
            full_advantages,
            highlight_ids,
            highlight_title,
            highlight_path,
            difficulty_values=difficulty_values,
            lof_values=lof_values,
        )
    if lof_values is not None:
        lof_curve_path = os.path.join(folder, f'{suffix}_advantage_lof_curve.png')
        curve_label = highlight_label or 'All samples'
        title = f"{dataset_label} | {split} | {curve_label} | ΔMSE vs LOF"
        _plot_advantage_lof_curve(lof_values, full_advantages, title, lof_curve_path)


def _plot_sample(output_path: str,
                 dataset_name: str,
                 dataset_idx: int,
                 input_series: np.ndarray,
                 truth_series: np.ndarray,
                 pred_a: np.ndarray,
                 pred_b: np.ndarray,
                 model_a_name: str,
                 model_b_name: str,
                 lead_value: float,
                 leading_model: str,
                 mse_a: float,
                 mse_b: float,
                 mae_a: float,
                 mae_b: float,
                 neighbor_hist_a: List[np.ndarray],
                 neighbor_fut_a: List[np.ndarray],
                 neighbor_hist_b: List[np.ndarray],
                 neighbor_fut_b: List[np.ndarray]) -> None:
    plt.figure(figsize=(12, 4))
    gs = plt.GridSpec(1, 2, width_ratios=[1, 1.2])
    ax_left = plt.subplot(gs[0])
    ax_right = plt.subplot(gs[1])

    ax_left.plot(np.arange(len(input_series)), input_series, color='tab:blue')
    ax_left.set_title(f'{dataset_name} | idx {dataset_idx}')
    ax_left.set_xlabel('Time step')
    ax_left.set_ylabel('Input value')

    def _plot_neighbor_set(ax, sequences, color, label, ground_truth, linestyle='-'):
        mse_nbr, mae_nbr = _compute_neighbor_metrics(sequences, ground_truth)
        label_with_metrics = label
        if not np.isnan(mse_nbr) and not np.isnan(mae_nbr):
            label_with_metrics = f'{label} (MSE={mse_nbr:.4f}, MAE={mae_nbr:.4f})'
        for idx, seq in enumerate(sequences):
            lbl = label_with_metrics if idx == 0 else None
            ax.plot(
                np.arange(len(seq)),
                seq,
                color=color,
                linestyle=linestyle,
                alpha=0.35,
                linewidth=1.0,
                label=lbl,
            )

    if neighbor_hist_a:
        _plot_neighbor_set(ax_left, neighbor_hist_a, 'orange', 'Neighbor hist', input_series)
    if neighbor_hist_b:
        _plot_neighbor_set(ax_left, neighbor_hist_b, 'orange', 'Neighbor hist', input_series)

    steps = np.arange(len(truth_series))
    ax_right.plot(steps, truth_series, label='Ground Truth', color='black')
    ax_right.plot(
        steps,
        pred_a,
        label=f"{model_a_name} (MSE={mse_a:.4f}, MAE={mae_a:.4f})",
        color='tab:green',
    )
    ax_right.plot(
        steps,
        pred_b,
        label=f"{model_b_name} (MSE={mse_b:.4f}, MAE={mae_b:.4f})",
        color='tab:red',
    )
    ax_right.set_title(f'{leading_model} lead: ΔMSE={lead_value:.5f}')
    ax_right.set_xlabel('Forecast horizon')
    ax_right.set_ylabel('Value')
    if neighbor_fut_a:
        _plot_neighbor_set(ax_right, neighbor_fut_a, 'orange', 'Neighbor fut', truth_series)
    if neighbor_fut_b:
        _plot_neighbor_set(ax_right, neighbor_fut_b, 'orange', 'Neighbor fut', truth_series)
    ax_right.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _select_top_indices(advantages: np.ndarray, top_k: int, candidate_positions: np.ndarray) -> np.ndarray:
    if candidate_positions.size == 0:
        return np.array([], dtype=int)
    positive_mask = advantages[candidate_positions] > 0
    valid_idx = candidate_positions[positive_mask]
    if valid_idx.size == 0:
        return np.array([], dtype=int)
    sorted_idx = valid_idx[np.argsort(advantages[valid_idx])[::-1]]
    return sorted_idx[:top_k]


def _resolve_requested_positions(shared_indices: np.ndarray, requested_indices: Sequence[int]) -> np.ndarray:
    if shared_indices.size == 0:
        return np.array([], dtype=int)
    lookup = {int(idx): pos for pos, idx in enumerate(shared_indices.tolist())}
    resolved: List[int] = []
    missing: List[int] = []
    for raw_idx in requested_indices:
        idx = int(raw_idx)
        pos = lookup.get(idx)
        if pos is None:
            missing.append(idx)
            continue
        resolved.append(pos)
    if missing:
        print(f"Warning: {len(missing)} specified sample indices not found among overlapping samples: {missing[:8]}")
    return np.asarray(resolved, dtype=int)


def _sanitize_model_dir(name: str) -> str:
    cleaned = name.strip().replace(' ', '_').replace(os.sep, '_')
    if not cleaned:
        cleaned = 'model'
    return cleaned


def _export_topk(folder: str,
                 indices: Sequence[int],
                 split_indices: Sequence[int],
                 advantages: np.ndarray,
                 full_advantages: np.ndarray,
                 full_mse_values: Optional[np.ndarray],
                 mse_a: np.ndarray,
                 mse_b: np.ndarray,
                 mae_a: np.ndarray,
                 mae_b: np.ndarray,
                 dataset,
                 plot_feature_index: int,
                 preds_a: np.ndarray,
                 preds_b: np.ndarray,
                 trues: np.ndarray,
                 input_cache: Dict[int, np.ndarray],
                 dataset_name: str,
                 model_a_name: str,
                 model_b_name: str,
                 leading_model: str,
                 neighbor_hist_a_data: Optional[List[Optional[np.ndarray]]],
                 neighbor_fut_a_data: Optional[List[Optional[np.ndarray]]],
                 neighbor_hist_b_data: Optional[List[Optional[np.ndarray]]],
                 neighbor_fut_b_data: Optional[List[Optional[np.ndarray]]],
                 neighbor_plot_limit: int,
                 tsne_cache: Optional[Dict[str, np.ndarray]],
                 tsne_suffix: str,
                 tsne_difficulty: Optional[np.ndarray],
                 tsne_lof: Optional[np.ndarray]) -> None:
    os.makedirs(folder, exist_ok=True)
    records = []
    highlight_ids: List[int] = []
    for rank, arr_idx in enumerate(indices, start=1):
        dataset_idx = split_indices[arr_idx]
        highlight_ids.append(int(dataset_idx))
        input_series = input_cache.setdefault(
            dataset_idx,
            _fetch_input_sequence(dataset, dataset_idx, plot_feature_index),
        )
        truth_series = trues[arr_idx]
        pred_a_series = preds_a[arr_idx]
        pred_b_series = preds_b[arr_idx]
        lead_value = advantages[arr_idx]
        neighbor_hist_a = _prepare_neighbor_sequences(neighbor_hist_a_data, arr_idx, plot_feature_index, neighbor_plot_limit)
        neighbor_hist_b = _prepare_neighbor_sequences(neighbor_hist_b_data, arr_idx, plot_feature_index, neighbor_plot_limit)
        neighbor_fut_a = _prepare_neighbor_sequences(neighbor_fut_a_data, arr_idx, plot_feature_index, neighbor_plot_limit)
        neighbor_fut_b = _prepare_neighbor_sequences(neighbor_fut_b_data, arr_idx, plot_feature_index, neighbor_plot_limit)
        filename = f'rank_{rank:03d}_idx_{dataset_idx}.png'
        output_path = os.path.join(folder, filename)
        _plot_sample(
            output_path,
            dataset_name,
            dataset_idx,
            input_series,
            truth_series,
            pred_a_series,
            pred_b_series,
            model_a_name,
            model_b_name,
            lead_value,
            leading_model,
            mse_a[arr_idx],
            mse_b[arr_idx],
            mae_a[arr_idx],
            mae_b[arr_idx],
            neighbor_hist_a,
            neighbor_fut_a,
            neighbor_hist_b,
            neighbor_fut_b,
        )
        records.append({
            'dataset_idx': int(dataset_idx),
            'rank': rank,
            'advantage': float(lead_value),
            'mse_model_a': float(mse_a[arr_idx]),
            'mse_model_b': float(mse_b[arr_idx]),
            'mae_model_a': float(mae_a[arr_idx]),
            'mae_model_b': float(mae_b[arr_idx]),
        })
    np.save(os.path.join(folder, 'topk_info.npy'), np.array(records, dtype=object))
    _maybe_save_tsne_plots(
        tsne_cache,
        full_mse_values,
        full_advantages,
        folder,
        tsne_suffix,
        highlight_ids=highlight_ids,
        highlight_label=leading_model,
        difficulty_values=tsne_difficulty,
        lof_values=tsne_lof,
    )


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Compare two experiments sample-by-sample using saved npy outputs.')
    # dataset args
    parser.add_argument('--data', type=str, required=True, help='Dataset name used during training (e.g., ETTm1, custom).')
    parser.add_argument('--root_path', type=str, required=True, help='Root path to dataset folder.')
    parser.add_argument('--data_path', type=str, required=True, help='Data file relative to root path.')
    parser.add_argument('--features', type=str, default='M', choices=['S', 'M', 'MS'], help='Feature setup (S, M, MS).')
    parser.add_argument('--target', type=str, default='OT', help='Target column name.')
    parser.add_argument('--freq', type=str, default='h', help='Temporal frequency string.')
    parser.add_argument('--seq_len', type=int, default=336, help='Encoder sequence length.')
    parser.add_argument('--label_len', type=int, default=168, help='Decoder label length.')
    parser.add_argument('--pred_len', type=int, default=96, help='Prediction horizon.')
    parser.add_argument('--batch_size', type=int, default=32, help='Dummy batch size used for rebuilding loaders.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of worker threads for loaders.')
    parser.add_argument('--channel_limit', type=int, default=-1, help='Optional channel limit when loading dataset.')
    parser.add_argument('--augmentation_ratio', type=float, default=0.0, help='Augmentation ratio; keep 0 for evaluation.')
    parser.add_argument('--embed', type=str, default='timeF', help='Embedding strategy (timeF, fixed, etc.).')

    # comparison args
    parser.add_argument('--split', type=str, required=True, choices=['train', 'val', 'test'], help='Dataset split to analyze.')
    parser.add_argument('--exp_a', type=str, required=True, help='Experiment directory for model A.')
    parser.add_argument('--exp_b', type=str, required=True, help='Experiment directory for model B.')
    parser.add_argument('--model_a_name', type=str, default='Model A', help='Readable name for experiment A.')
    parser.add_argument('--model_b_name', type=str, default='Model B', help='Readable name for experiment B.')
    parser.add_argument('--dataset_name', type=str, default='', help='Dataset alias for figure titles (defaults to --data).')
    parser.add_argument('--top_k', type=int, default=20, help='How many top samples to visualize per model.')
    parser.add_argument('--specified_sample_idx', type=int, nargs='+', default=None,
                        help='Explicit dataset indices to visualize. Overrides automatic advantage-based selection.')
    parser.add_argument('--plot_feature_index', type=int, default=0, help='Feature index to visualize (0-based). Default is 0 (first feature).')
    parser.add_argument('--sparsity_stride', type=int, default=30, help='Stride when sampling candidate indices for top-k.')
    parser.add_argument('--output_dir', type=str, required=True, help='Where to write comparison artifacts.')
    parser.add_argument('--neighbor_plot_limit', type=int, default=3, help='Maximum number of neighbor sequences to overlay per model.')
    parser.add_argument('--tsne_perplexity', type=float, default=30.0, help='Perplexity for t-SNE embeddings.')
    parser.add_argument('--tsne_iter', type=int, default=1000, help='Number of optimization iterations for t-SNE.')
    parser.add_argument('--tsne_random_seed', type=int, default=0, help='Random seed for t-SNE initialization.')
    parser.add_argument('--difficulty_npy', type=str, default='', help='Optional npy file with [dataset_idx, difficulty] rows for coloring highlights.')
    parser.add_argument('--lof_neighbors', type=int, default=20, help='Neighbor count for LocalOutlierFactor coloring.')
    parser.add_argument('--difficulty_default_value', type=float, default=0.0, help='Difficulty fallback value when an index is missing.')
    return parser.parse_args()


def main() -> None:
    args = parse_cli()
    split = _normalize_split_name(args.split)
    dataset_name = args.dataset_name or args.data

    dataset_args = _build_dataset_args(args)
    dataset, _ = data_provider(dataset_args, flag=split)
    tsne_cache = _build_tsne_cache(
        dataset,
        dataset_label=dataset_name,
        split=split,
        perplexity=args.tsne_perplexity,
        iterations=args.tsne_iter,
        seed=args.tsne_random_seed,
        feature_index=args.plot_feature_index,
        lof_neighbors=args.lof_neighbors,
    )
    tsne_dataset_indices = tsne_cache['dataset_indices'] if tsne_cache else None
    tsne_lof_values = tsne_cache.get('lof_values') if tsne_cache else None
    difficulty_mapping = _load_difficulty_mapping(args.difficulty_npy)
    tsne_difficulty_values = _project_difficulty_values(
        tsne_dataset_indices,
        difficulty_mapping,
        float(args.difficulty_default_value),
    )
    if tsne_difficulty_values is not None and tsne_lof_values is not None:
        overall_curve_path = os.path.join(args.output_dir, 'difficulty_lof_curve.png')
        curve_title = f"{dataset_name} | {split} | Difficulty vs LOF"
        _plot_difficulty_lof_curve(tsne_difficulty_values, tsne_lof_values, curve_title, overall_curve_path)

    preds_a, trues_a, indices_a, neighbor_hist_a_raw, neighbor_fut_a_raw = _load_experiment_outputs(args.exp_a, split)
    preds_b, trues_b, indices_b, neighbor_hist_b_raw, neighbor_fut_b_raw = _load_experiment_outputs(args.exp_b, split)

    lookup_a = _build_lookup(preds_a, trues_a, indices_a, neighbor_hist=neighbor_hist_a_raw, neighbor_fut=neighbor_fut_a_raw)
    lookup_b = _build_lookup(preds_b, trues_b, indices_b, neighbor_hist=neighbor_hist_b_raw, neighbor_fut=neighbor_fut_b_raw)

    (
        shared_indices,
        aligned_preds_a,
        aligned_preds_b,
        aligned_trues,
        neighbor_hist_a,
        neighbor_fut_a,
        neighbor_hist_b,
        neighbor_fut_b,
    ) = _align_samples(lookup_a, lookup_b)
    shared_indices = np.asarray(shared_indices)
    specified_positions = None
    if args.specified_sample_idx:
        specified_positions = _resolve_requested_positions(shared_indices, args.specified_sample_idx)
        if specified_positions.size == 0:
            raise ValueError('None of the specified sample indices were found among overlapping samples.')
        print(f"Using {specified_positions.size} user-specified sample indices; bypassing automatic advantage selection.")

    channel_mse_a = _mse_per_sample_per_channel(aligned_preds_a, aligned_trues)
    channel_mse_b = _mse_per_sample_per_channel(aligned_preds_b, aligned_trues)
    channel_advantages_matrix = channel_mse_b - channel_mse_a  # shape (samples, channels)
    channel_mean_adv_a, channel_ratio_a = _summarize_channel_advantage(channel_advantages_matrix)
    channel_mean_adv_b, channel_ratio_b = _summarize_channel_advantage(-channel_advantages_matrix)

    visual_preds_a = _extract_feature(aligned_preds_a, args.plot_feature_index)
    visual_preds_b = _extract_feature(aligned_preds_b, args.plot_feature_index)
    visual_trues = _extract_feature(aligned_trues, args.plot_feature_index)

    neighbor_mse_a, _ = _compute_neighbor_error_arrays(
        neighbor_fut_a,
        visual_trues,
        args.plot_feature_index,
        args.neighbor_plot_limit,
    )
    neighbor_mse_b, _ = _compute_neighbor_error_arrays(
        neighbor_fut_b,
        visual_trues,
        args.plot_feature_index,
        args.neighbor_plot_limit,
    )

    mse_a = _mse_per_sample(visual_preds_a, visual_trues)
    mse_b = _mse_per_sample(visual_preds_b, visual_trues)
    mae_a = _mae_per_sample(visual_preds_a, visual_trues)
    mae_b = _mae_per_sample(visual_preds_b, visual_trues)
    advantages_a = mse_b - mse_a  # positive when model A better
    advantages_b = mse_a - mse_b  # positive when model B better

    os.makedirs(args.output_dir, exist_ok=True)
    cache_inputs: Dict[int, np.ndarray] = {}

    full_mse_a = _build_full_metric_vector(tsne_dataset_indices, shared_indices, mse_a) if tsne_dataset_indices is not None else None
    full_mse_b = _build_full_metric_vector(tsne_dataset_indices, shared_indices, mse_b) if tsne_dataset_indices is not None else None
    full_adv_a = _build_full_metric_vector(tsne_dataset_indices, shared_indices, advantages_a) if tsne_dataset_indices is not None else None
    full_adv_b = _build_full_metric_vector(tsne_dataset_indices, shared_indices, advantages_b) if tsne_dataset_indices is not None else None
    full_neighbor_mse_a = _build_full_metric_vector(tsne_dataset_indices, shared_indices, neighbor_mse_a) if neighbor_mse_a is not None and tsne_dataset_indices is not None else None
    full_neighbor_mse_b = _build_full_metric_vector(tsne_dataset_indices, shared_indices, neighbor_mse_b) if neighbor_mse_b is not None and tsne_dataset_indices is not None else None

    neighbor_advantage_a = None
    if neighbor_mse_a is not None:
        neighbor_advantage_a = np.where(np.isfinite(neighbor_mse_a), mse_a - neighbor_mse_a, np.nan)
    neighbor_advantage_b = None
    if neighbor_mse_b is not None:
        neighbor_advantage_b = np.where(np.isfinite(neighbor_mse_b), mse_b - neighbor_mse_b, np.nan)
    full_neighbor_adv_a = _build_full_metric_vector(tsne_dataset_indices, shared_indices, neighbor_advantage_a) if neighbor_advantage_a is not None and tsne_dataset_indices is not None else None
    full_neighbor_adv_b = _build_full_metric_vector(tsne_dataset_indices, shared_indices, neighbor_advantage_b) if neighbor_advantage_b is not None and tsne_dataset_indices is not None else None

    stride = max(1, args.sparsity_stride)
    candidate_positions = np.arange(len(shared_indices), dtype=int)
    sparse_positions = candidate_positions[::stride]

    top_idx_a = specified_positions if specified_positions is not None else _select_top_indices(advantages_a, args.top_k, sparse_positions)
    a_folder = os.path.join(args.output_dir, _sanitize_model_dir(args.model_a_name))
    _export_topk(
        folder=a_folder,
        indices=top_idx_a,
        split_indices=shared_indices,
        advantages=advantages_a,
        full_advantages=full_adv_a,
        full_mse_values=full_mse_a,
        mse_a=mse_a,
        mse_b=mse_b,
        mae_a=mae_a,
        mae_b=mae_b,
        dataset=dataset,
        plot_feature_index=args.plot_feature_index,
        preds_a=visual_preds_a,
        preds_b=visual_preds_b,
        trues=visual_trues,
        input_cache=cache_inputs,
        dataset_name=dataset_name,
        model_a_name=args.model_a_name,
        model_b_name=args.model_b_name,
        leading_model=args.model_a_name,
        neighbor_hist_a_data=neighbor_hist_a,
        neighbor_fut_a_data=neighbor_fut_a,
        neighbor_hist_b_data=neighbor_hist_b,
        neighbor_fut_b_data=neighbor_fut_b,
        neighbor_plot_limit=args.neighbor_plot_limit,
        tsne_cache=tsne_cache,
        tsne_suffix='topk',
        tsne_difficulty=tsne_difficulty_values,
        tsne_lof=tsne_lof_values,
    )
    _plot_channel_advantage_histograms(
        folder=a_folder,
        model_label=args.model_a_name,
        mean_advantage=channel_mean_adv_a,
        advantage_ratio=channel_ratio_a,
    )

    if neighbor_advantage_a is not None:
        ra_idx_a = specified_positions if specified_positions is not None else _select_top_indices(neighbor_advantage_a, args.top_k, sparse_positions)
        if ra_idx_a.size > 0:
            ra_folder_a = os.path.join(args.output_dir, f"RA_{_sanitize_model_dir(args.model_a_name)}")
            _export_topk(
                folder=ra_folder_a,
                indices=ra_idx_a,
                split_indices=shared_indices,
                advantages=neighbor_advantage_a,
                full_advantages=full_neighbor_adv_a,
                full_mse_values=full_neighbor_mse_a,
                mse_a=mse_a,
                mse_b=mse_b,
                mae_a=mae_a,
                mae_b=mae_b,
                dataset=dataset,
                plot_feature_index=args.plot_feature_index,
                preds_a=visual_preds_a,
                preds_b=visual_preds_b,
                trues=visual_trues,
                input_cache=cache_inputs,
                dataset_name=dataset_name,
                model_a_name=args.model_a_name,
                model_b_name=args.model_b_name,
                leading_model=f'Neighbors vs {args.model_a_name}',
                neighbor_hist_a_data=neighbor_hist_a,
                neighbor_fut_a_data=neighbor_fut_a,
                neighbor_hist_b_data=neighbor_hist_b,
                neighbor_fut_b_data=neighbor_fut_b,
                neighbor_plot_limit=args.neighbor_plot_limit,
                tsne_cache=tsne_cache,
                tsne_suffix='ra_topk',
                tsne_difficulty=tsne_difficulty_values,
                tsne_lof=tsne_lof_values,
            )

    top_idx_b = specified_positions if specified_positions is not None else _select_top_indices(advantages_b, args.top_k, sparse_positions)
    b_folder = os.path.join(args.output_dir, _sanitize_model_dir(args.model_b_name))
    _export_topk(
        folder=b_folder,
        indices=top_idx_b,
        split_indices=shared_indices,
        advantages=advantages_b,
        full_advantages=full_adv_b,
        full_mse_values=full_mse_b,
        mse_a=mse_a,
        mse_b=mse_b,
        mae_a=mae_a,
        mae_b=mae_b,
        dataset=dataset,
        plot_feature_index=args.plot_feature_index,
        preds_a=visual_preds_a,
        preds_b=visual_preds_b,
        trues=visual_trues,
        input_cache=cache_inputs,
        dataset_name=dataset_name,
        model_a_name=args.model_a_name,
        model_b_name=args.model_b_name,
        leading_model=args.model_b_name,
        neighbor_hist_a_data=neighbor_hist_a,
        neighbor_fut_a_data=neighbor_fut_a,
        neighbor_hist_b_data=neighbor_hist_b,
        neighbor_fut_b_data=neighbor_fut_b,
        neighbor_plot_limit=args.neighbor_plot_limit,
        tsne_cache=tsne_cache,
        tsne_suffix='topk',
        tsne_difficulty=tsne_difficulty_values,
        tsne_lof=tsne_lof_values,
    )
    _plot_channel_advantage_histograms(
        folder=b_folder,
        model_label=args.model_b_name,
        mean_advantage=channel_mean_adv_b,
        advantage_ratio=channel_ratio_b,
    )

    if neighbor_advantage_b is not None:
        ra_idx_b = specified_positions if specified_positions is not None else _select_top_indices(neighbor_advantage_b, args.top_k, sparse_positions)
        if ra_idx_b.size > 0:
            ra_folder_b = os.path.join(args.output_dir, f"RA_{_sanitize_model_dir(args.model_b_name)}")
            _export_topk(
                folder=ra_folder_b,
                indices=ra_idx_b,
                split_indices=shared_indices,
                advantages=neighbor_advantage_b,
                full_advantages=full_neighbor_adv_b,
                full_mse_values=full_neighbor_mse_b,
                mse_a=mse_a,
                mse_b=mse_b,
                mae_a=mae_a,
                mae_b=mae_b,
                dataset=dataset,
                plot_feature_index=args.plot_feature_index,
                preds_a=visual_preds_a,
                preds_b=visual_preds_b,
                trues=visual_trues,
                input_cache=cache_inputs,
                dataset_name=dataset_name,
                model_a_name=args.model_a_name,
                model_b_name=args.model_b_name,
                leading_model=f'Neighbors vs {args.model_b_name}',
                neighbor_hist_a_data=neighbor_hist_a,
                neighbor_fut_a_data=neighbor_fut_a,
                neighbor_hist_b_data=neighbor_hist_b,
                neighbor_fut_b_data=neighbor_fut_b,
                neighbor_plot_limit=args.neighbor_plot_limit,
                tsne_cache=tsne_cache,
                tsne_suffix='ra_topk',
                tsne_difficulty=tsne_difficulty_values,
                tsne_lof=tsne_lof_values,
            )

    summary = [
        f"Total overlapping samples: {len(shared_indices)}",
        f"{args.model_a_name} advantage count: {len(top_idx_a)}",
        f"{args.model_b_name} advantage count: {len(top_idx_b)}",
        f"Artifacts saved under {args.output_dir}",
    ]
    print('\n'.join(summary))

    # Write summary CSV
    summary_path = os.path.join(args.output_dir, 'model_comparison_summary.csv')
    with open(summary_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Model', 'Total MSE', 'Total MAE'])
        writer.writerow([args.model_a_name, np.mean(mse_a), np.mean(mae_a)])
        writer.writerow([args.model_b_name, np.mean(mse_b), np.mean(mae_b)])
    print(f"Summary CSV saved to {summary_path}")


if __name__ == '__main__':
    main()
