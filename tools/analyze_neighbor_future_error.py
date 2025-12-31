"""Compute neighbor-averaged future error per test sample and correlate with sample difficulty."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import torch
from easydict import EasyDict as edict

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from data_provider.data_factory import data_provider
from retrieval.retrieval_builder_v2 import RetrievalBuilder


# Default inference artifacts come from a representative PhaseFormer run; override via CLI.
DEFAULT_RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "logs",
    "PhaseFormer",
    "long_term_forecast_20-02-46_PhaseFormer_custom_NewPhaseFormer_Weather_192-96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0",
    "results",
)

DEFAULT_NOTEBOOK_ARGS: Dict[str, Any] = {
    "signature": "weather_nb_demo",
    "cache_dir": os.path.join(PROJECT_ROOT, "cache", "retrieval"),
    "topk": 5,
    "kb_stride": 4,
    "batch_size": 16,
    "num_workers": 4,
    "sample_idx": 0,
    "channel_idx": 0,
    "model_type": "full_sequence",
    "tail_steps": 32,
    "subset_steps": "",
    "plot_dir": os.path.join(PROJECT_ROOT, "analysis_plots_weather", "retrieval_demo"),
}


def build_weather_args(batch_size: int, num_workers: int) -> edict:
    """Reuse weather data args to match RetrievalBuilder expectations."""

    return edict(
        {
            "data": "custom",
            "root_path": os.path.join(PROJECT_ROOT, "data", "weather"),
            "data_path": "weather.csv",
            "features": "M",
            "target": "OT",
            "freq": "h",
            "batch_size": batch_size,
            "augmentation_ratio": 0.0,
            "num_workers": num_workers,
            "log_root": os.path.join(PROJECT_ROOT, "logs", "PhaseFormerRun"),
            "inverse": False,
            "enc_in": 21,
            "dec_in": 21,
            "c_out": 21,
            "seq_len": 192,
            "label_len": 48,
            "pred_len": 96,
        }
    )


def build_builder_config(signature: str,
                         cache_dir: str,
                         topk: int,
                         kb_stride: int,
                         data_args: edict,
                         embedding_model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate run parameters into RetrievalBuilder kwargs."""

    return {
        "seq_len": int(data_args.seq_len),
        "pred_len": int(data_args.pred_len),
        "channels": int(data_args.enc_in),
        "signature": signature,
        "cache_dir": cache_dir,
        "topk": int(topk),
        "kb_stride": int(kb_stride),
        "retrieval_target": "values",
        "normalize_embeddings": False,
        "embedding_model": embedding_model_cfg,
    }


def load_datasets(data_args: edict):
    """Instantiate the weather datasets via the shared data provider."""

    train_set, _ = data_provider(data_args, "train")
    val_set, _ = data_provider(data_args, "val")
    test_set, _ = data_provider(data_args, "test")
    return train_set, val_set, test_set


def parse_subset_steps(raw: str) -> List[int]:
    if not raw:
        return []
    tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
    return [int(tok) for tok in tokens]


def load_args_from_edict(config: Optional[Dict[str, Any]]) -> edict:
    """Load RetrievalBuilder args from dict/EasyDict (shared with notebooks)."""

    args_dict = dict(DEFAULT_NOTEBOOK_ARGS)
    if config is not None:
        args_dict.update(config)

    args = edict(args_dict)

    for field in [
        "topk",
        "kb_stride",
        "batch_size",
        "num_workers",
        "sample_idx",
        "channel_idx",
        "tail_steps",
    ]:
        args[field] = int(args[field])

    subset_field = args.subset_steps
    if isinstance(subset_field, str):
        args.subset_steps = parse_subset_steps(subset_field)
    elif isinstance(subset_field, (list, tuple)):
        args.subset_steps = [int(idx) for idx in subset_field]
    else:
        args.subset_steps = []

    return args


def get_retrieval_builder(config: Optional[Dict[str, Any]] = None):
    """Spin up RetrievalBuilder and weather datasets using shared helpers."""

    args = load_args_from_edict(config)
    data_args = build_weather_args(batch_size=args.batch_size, num_workers=args.num_workers)

    print("Loading weather datasets...")
    train_set, val_set, test_set = load_datasets(data_args)

    model_config: Dict[str, Any] = {"type": args.model_type}
    if args.model_type == "tail_focus":
        model_config["keep_steps"] = args.tail_steps
    if args.model_type == "step_subset":
        if not args.subset_steps:
            raise ValueError("step_subset model_type requires subset_steps input")
        model_config["indices"] = args.subset_steps

    builder_config = build_builder_config(
        signature=args.signature,
        cache_dir=args.cache_dir,
        topk=args.topk,
        kb_stride=args.kb_stride,
        data_args=data_args,
        embedding_model_cfg=model_config,
    )

    print("Building retrieval caches (reuse if available)...")
    builder = RetrievalBuilder(builder_config, model=None)
    builder.build_if_needed(train_set, val_set, test_set)

    return builder, train_set, val_set, test_set


def _tensor_to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


def _error_value(pred: np.ndarray, target: np.ndarray, metric: str) -> float:
    if metric == "mse":
        return float(np.mean((pred - target) ** 2))
    if metric == "mae":
        return float(np.mean(np.abs(pred - target)))
    raise ValueError(f"Unsupported error metric: {metric}")


def _reshape_prediction_future(pred_seq: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reshape prediction tensor to match the target future shape (supports (pred_len, C) or (C, pred_len))."""

    arr = np.asarray(pred_seq, dtype=np.float32)
    if arr.shape == target_shape:
        return arr

    if arr.ndim == 2 and len(target_shape) == 2:
        fut_len, channels = target_shape
        if arr.shape == (channels, fut_len):
            return arr.T
    if arr.ndim == 1 and arr.size == int(np.prod(target_shape)):
        return arr.reshape(target_shape)

    raise ValueError(
        f"Unable to reshape prediction tensor from shape {arr.shape} to target future shape {target_shape}."
    )


_SHAPE_EPS = 1e-6


def _future_statistics(future: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fut = np.asarray(future, dtype=np.float32)
    mean = np.mean(fut, axis=0)
    std = np.std(fut, axis=0)
    std = np.where(std < _SHAPE_EPS, 1.0, std)
    return mean, std


def _normalize_future_shape(future: np.ndarray) -> np.ndarray:
    mean, std = _future_statistics(future)
    return (np.asarray(future, dtype=np.float32) - mean) / std


def _zscore_series(series: np.ndarray) -> np.ndarray:
    arr = np.asarray(series, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < _SHAPE_EPS:
        std = 1.0
    return (arr - mean) / std


def _history_statistics(history: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hist = np.asarray(history, dtype=np.float32)
    mean = np.mean(hist, axis=0)
    std = np.std(hist, axis=0)
    std = np.where(std < _SHAPE_EPS, 1.0, std)
    last = hist[-1]
    return mean, std, last


def _denormalize_future_shape(normalized_future: np.ndarray,
                              mean: np.ndarray,
                              std: np.ndarray,
                              last_history: np.ndarray) -> np.ndarray:
    restored = normalized_future * std + mean
    if restored.ndim >= 1:
        offset = last_history - restored[0]
        restored = restored + offset
    return restored.astype(np.float32)


def load_model_predictions(result_dir: str, expected_len: int) -> np.ndarray:
    """Load model test predictions and ensure they align with dataset length."""

    pred_path = Path(result_dir) / "test_pred.npy"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing test_pred.npy under {result_dir}")
    preds = np.load(pred_path)
    if preds.shape[0] != expected_len:
        raise ValueError(
            f"Prediction batch size {preds.shape[0]} does not match dataset len {expected_len}."
            " Ensure the provided result_dir corresponds to the same splitter.")
    return preds.astype(np.float32)


def _load_result_array(result_dir: str, filename: str) -> np.ndarray:
    path = Path(result_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {filename} under {result_dir}")
    return np.load(path)


def compute_neighbor_future_errors(builder: RetrievalBuilder,
                                   test_dataset: Any,
                                   channel_indices: List[int],
                                   neighbor_k: int,
                                   metric: str,
                                   model_predictions: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Collect per-channel errors after averaging normalized neighbor futures and re-scaling to the sample."""

    if not getattr(builder, "_prepared", False):  # pylint: disable=protected-access
        raise RuntimeError("Builder must be built before computing neighbor metrics.")

    dataset_len = len(test_dataset)
    records: List[Dict[str, Any]] = []

    for sample_idx in tqdm(range(dataset_len)):
        for channel_idx in channel_indices:
            bundle = builder.get_sample_with_neighbors(
                split="test",
                sample_idx=sample_idx,
                channel_idx=channel_idx,
                topk=neighbor_k,
            )
            sample_future_full = _tensor_to_numpy(bundle["sample"]["future"])
            sample_future = _tensor_to_numpy(bundle["sample"]["future_channel"])
            sample_history = _tensor_to_numpy(bundle["sample"]["history_channel"])
            sample_mean, sample_scale, sample_last = _history_statistics(sample_history)
            normalized_futures = []
            for neighbor in bundle["neighbors"]:
                if "future_channel" in neighbor:
                    neighbor_future = _tensor_to_numpy(neighbor["future_channel"])
                    normalized_futures.append(_normalize_future_shape(neighbor_future))
            if normalized_futures:
                stacked = np.stack(normalized_futures, axis=0)
                mean_normalized = stacked.mean(axis=0)
                mean_future = _denormalize_future_shape(mean_normalized, sample_mean, sample_scale, sample_last)
                err = _error_value(mean_future, sample_future, metric)
            else:
                err = float("nan")
            model_err = float("nan")
            if model_predictions is not None:
                pred_tensor = model_predictions[sample_idx]
                full_future = _reshape_prediction_future(pred_tensor, sample_future_full.shape)
                if full_future.ndim == 2:
                    model_future = full_future[:, channel_idx]
                else:
                    model_future = full_future
                model_err = _error_value(model_future, sample_future, metric)
            delta = err - model_err if np.isfinite(err) and np.isfinite(model_err) else float("nan")
            records.append(
                {
                    "sample_idx": sample_idx,
                    "channel_idx": channel_idx,
                    "error": err,
                    "neighbor_error": err,
                    "model_error": model_err,
                    "delta_error": delta,
                    "neighbor_count": len(normalized_futures),
                    "future_length": int(sample_future.size),
                }
            )

    return records


def load_difficulty_lookup(path: str) -> Dict[int, float]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Difficulty file not found: {file_path}")
    pairs = np.load(file_path)
    lookup = {int(idx): float(score) for idx, score in pairs}
    if not lookup:
        raise RuntimeError(f"Difficulty file {file_path} is empty")
    return lookup


def align_with_difficulty(records: Iterable[Dict[str, Any]],
                          difficulty: Dict[int, float]) -> List[Dict[str, Any]]:
    aligned = []
    for row in records:
        score = difficulty.get(row["sample_idx"])
        if score is None or not np.isfinite(row["error"]):
            continue
        aligned.append({**row, "difficulty": score})
    return aligned


def summarize_records(records: List[Dict[str, Any]]) -> None:
    total = len(records)
    finite_neighbor = [row["error"] for row in records if np.isfinite(row["error"])]
    finite_model = [row["model_error"] for row in records if np.isfinite(row.get("model_error", float("nan")))]
    if not finite_neighbor:
        print("No finite errors were computed.")
        return
    finite = len(finite_neighbor)
    print(
        f"Computed errors for {total} samples | finite={finite} ({finite / max(total, 1):.1%}) | "
        f"neighbor mean={np.mean(finite_neighbor):.6f} | neighbor median={np.median(finite_neighbor):.6f}",
    )
    if finite_model:
        model_better = sum(
            np.isfinite(row.get("delta_error", float("nan"))) and row["delta_error"] > 0.0 for row in records
        )
        neighbor_better = sum(
            np.isfinite(row.get("delta_error", float("nan"))) and row["delta_error"] < 0.0 for row in records
        )
        print(
            f"Model error mean={np.mean(finite_model):.6f} | median={np.median(finite_model):.6f} | "
            f"model better samples={model_better} | neighbor better samples={neighbor_better}"
        )


def plot_metric_vs_difficulty(metric_values: np.ndarray,
                              difficulties: np.ndarray,
                              output_dir: str,
                              filename: str,
                              title: str,
                              annotation: Optional[str] = None) -> Optional[Path]:
    mask = np.isfinite(metric_values) & np.isfinite(difficulties)
    if np.count_nonzero(mask) < 3:
        print(f"Skipping plot '{filename}' due to insufficient finite samples.")
        return None
    filtered_metrics = metric_values[mask]
    filtered_difficulty = difficulties[mask]
    corr = float(np.corrcoef(filtered_difficulty, filtered_metrics)[0, 1]) if filtered_metrics.size > 1 else float("nan")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(filtered_difficulty, filtered_metrics, s=12, alpha=0.65, color="#4C72B0")
    ax.set_xlabel("Difficulty score")
    ax.set_ylabel(title)
    ax.set_title(f"{title} vs difficulty | r={corr:.3f}")
    if annotation:
        ax.text(
            0.02,
            0.98,
            annotation,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontsize=9,
            bbox={'boxstyle': 'round,pad=0.2', 'fc': 'white', 'ec': 'none', 'alpha': 0.8},
        )
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {title} scatter to {out_path} (r={corr:.4f})")
    return out_path


def visualize_neighbor_improvement_examples(builder: RetrievalBuilder,
                                            records: List[Dict[str, Any]],
                                            neighbor_k: int,
                                            output_dir: str,
                                            model_predictions: Optional[np.ndarray],
                                            max_examples: int) -> None:
    if max_examples <= 0:
        return
    if not records:
        print("No neighbor-better samples available for visualization.")
        return
    if model_predictions is None:
        print("Skipping qualitative visualization because model predictions are unavailable.")
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = plt.get_cmap("tab10")

    for rank, record in enumerate(records[:max_examples], start=1):
        sample_idx = int(record["sample_idx"])
        channel_idx = int(record["channel_idx"])
        bundle = builder.get_sample_with_neighbors(
            split="test",
            sample_idx=sample_idx,
            channel_idx=channel_idx,
            topk=neighbor_k,
        )
        sample_history = _tensor_to_numpy(bundle["sample"]["history_channel"])
        sample_future_full = _tensor_to_numpy(bundle["sample"]["future"])
        sample_future = _tensor_to_numpy(bundle["sample"]["future_channel"])

        neighbor_histories = []
        neighbor_future_shapes = []
        for neighbor in bundle["neighbors"]:
            if "history_channel" in neighbor:
                neighbor_histories.append(_tensor_to_numpy(neighbor["history_channel"]))
            if "future_channel" in neighbor:
                neighbor_future = _tensor_to_numpy(neighbor["future_channel"])
                neighbor_future_shapes.append(_normalize_future_shape(neighbor_future))

        if not neighbor_future_shapes:
            continue

        stacked_shapes = np.stack(neighbor_future_shapes, axis=0)
        mean_shape = stacked_shapes.mean(axis=0)

        pred_tensor = model_predictions[sample_idx]
        full_future = _reshape_prediction_future(pred_tensor, sample_future_full.shape)
        if full_future.ndim == 2:
            model_future = full_future[:, channel_idx]
        else:
            model_future = full_future

        sample_future_norm = _normalize_future_shape(sample_future)
        model_future_norm = _normalize_future_shape(model_future)

        time_hist = np.arange(sample_history.shape[0])
        time_future = np.arange(sample_future.shape[0])

        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=False)

        axes[0].plot(time_hist, _zscore_series(sample_history), label="sample history", color="#111111", linewidth=2.0)
        for idx, hist in enumerate(neighbor_histories):
            axes[0].plot(
                time_hist,
                _zscore_series(hist),
                color=palette(idx % palette.N),
                alpha=0.6,
                linewidth=0.8,
                label="neighbor history" if idx == 0 else None,
            )
        axes[0].set_title("History (per-series z-score)")
        axes[0].set_ylabel("z-score")
        axes[0].grid(True, linestyle="--", alpha=0.3)
        axes[0].legend(loc="upper left", fontsize=8)

        for idx, shape in enumerate(neighbor_future_shapes):
            axes[1].plot(
                time_future,
                shape,
                color=palette(idx % palette.N),
                alpha=0.5,
                linewidth=0.8,
                label="neighbor future" if idx == 0 else None,
            )
        axes[1].plot(time_future, mean_shape, color="#D81B60", linewidth=2.0, label="neighbor mean")
        axes[1].plot(time_future, model_future_norm, color="#1B9E77", linewidth=1.5, label="model pred")
        axes[1].plot(time_future, sample_future_norm, color="#000000", linewidth=1.5, linestyle="--", label="ground truth")
        axes[1].set_title("Future (shape-normalized)")
        axes[1].set_xlabel("Future step")
        axes[1].set_ylabel("normalized value")
        axes[1].grid(True, linestyle="--", alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"sample {sample_idx} | channel {channel_idx} | neighbor_err={record['error']:.4f} | model_err={record['model_error']:.4f}",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = out_dir / f"sample{sample_idx}_ch{channel_idx}_rank{rank}.png"
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        print(f"Saved qualitative comparison to {out_path}")

def check_dataset_alignment(test_dataset: Any,
                            result_dir: str,
                            sample_count: int = 8,
                            atol: float = 1e-5) -> None:
    """Randomly sample dataset entries to verify test_true rows match provider outputs."""

    indices = _load_result_array(result_dir, "test_indices.npy").astype(np.int64)
    trues = _load_result_array(result_dir, "test_true.npy").astype(np.float32)
    if indices.shape[0] != trues.shape[0]:
        raise ValueError(
            f"test_indices length {indices.shape[0]} does not match test_true rows {trues.shape[0]}"
        )
    if indices.size == 0:
        print("No entries found in test_indices/test_true; skipping alignment check.")
        return

    pred_len = getattr(test_dataset, 'pred_len', trues.shape[1])
    max_samples = min(sample_count, indices.shape[0])
    rng = np.random.default_rng(42)
    chosen_positions = rng.choice(indices.shape[0], size=max_samples, replace=False)
    mismatches: List[str] = []

    for pos in chosen_positions:
        dataset_idx = int(indices[pos])
        _, _, seq_y, _, _ = test_dataset[dataset_idx]
        seq_y = np.asarray(seq_y, dtype=np.float32)
        dataset_future = seq_y[-pred_len:]
        file_future = trues[pos]
        if dataset_future.shape != file_future.shape:
            mismatches.append(
                f"idx {dataset_idx}: dataset future shape {dataset_future.shape} vs file {file_future.shape}"
            )
            continue
        max_diff = float(np.max(np.abs(dataset_future - file_future)))
        if not np.allclose(dataset_future, file_future, atol=atol):
            mismatches.append(f"idx {dataset_idx}: max abs diff {max_diff:.3e}")

    if mismatches:
        mismatch_preview = '\n  '.join(mismatches)
        raise ValueError(
            "Alignment check failed; dataset futures differ from test_true for sampled indices:\n  "
            + mismatch_preview
        )
    print(f"Alignment check passed for {max_samples} samples (atol={atol}).")



def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze neighbor future averages vs. difficulty for weather test set",
    )
    parser.add_argument("--signature", default="weather_identity_demo", help="Cache signature identifier")
    parser.add_argument("--cache-dir", default=os.path.join(PROJECT_ROOT, "cache", "retrieval"),
                        help="Directory to store/reuse retrieval caches")
    parser.add_argument("--topk", type=int, default=5, help="Top-k neighbors to store in retrieval caches")
    parser.add_argument("--kb-stride", type=int, default=4, help="Stride for knowledge base subsampling")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for weather dataloader")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--model-type", choices=["full_sequence", "tail_focus", "step_subset"],
                        default="full_sequence", help="Embedding strategy")
    parser.add_argument("--tail-steps", type=int, default=32,
                        help="Keep steps when model-type=tail_focus")
    parser.add_argument("--subset-steps", default="",
                        help="Comma-separated indices when model-type=step_subset")
    parser.add_argument("--channel-idx", type=int, default=-1,
                        help="Channel index for inspection (set to -1 to analyze all channels)")
    parser.add_argument("--neighbor-topk", type=int, default=5,
                        help="Neighbor count to average for future predictions (default aligns with top-5 requirement)")
    parser.add_argument("--error-metric", choices=["mse", "mae"], default="mse",
                        help="Error metric between averaged neighbor future and ground truth future")
    parser.add_argument("--difficulty-path",
                        default=os.path.join(PROJECT_ROOT, "logs", "difficulty",
                                              "Weather_test_phaseformer_difficulty.npy"),
                        help="Numpy file containing per-sample difficulty pairs")
    parser.add_argument("--plot-dir", default=os.path.join(PROJECT_ROOT, "logs", "retrieval_analysis"),
                        help="Directory to save scatter plot output")
    parser.add_argument("--result-dir", default=DEFAULT_RESULT_DIR,
                        help="Directory containing test_pred.npy/test_indices.npy for the model to compare against neighbor averages")
    parser.add_argument("--alignment-samples", type=int, default=128,
                        help="Number of random samples to check when --verify-alignment is enabled")
    parser.add_argument("--viz-top", type=int, default=5,
                        help="Visualize this many neighbor-better channel samples (0 disables qualitative plots)")
    parser.add_argument("--viz-output-dir",
                        default=os.path.join(PROJECT_ROOT, "analysis_plots_weather", "neighbor_examples"),
                        help="Directory to store qualitative history/future plots")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()

    builder_cfg = edict({
        "signature": args.signature,
        "cache_dir": args.cache_dir,
        "topk": args.topk,
        "kb_stride": args.kb_stride,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "model_type": args.model_type,
        "tail_steps": args.tail_steps,
        "subset_steps": args.subset_steps,
    })

    builder, _, _, test_set = get_retrieval_builder(builder_cfg)
    if args.channel_idx >= 0:
        target_channels = [int(args.channel_idx)]
    else:
        target_channels = list(range(int(builder.channels)))

    model_preds = None
    if args.result_dir:
        model_preds = load_model_predictions(args.result_dir, expected_len=len(test_set))
        check_dataset_alignment(test_set, args.result_dir, sample_count=args.alignment_samples)

    print("Computing neighbor-averaged future errors ...")
    raw_records = compute_neighbor_future_errors(
        builder=builder,
        test_dataset=test_set,
        channel_indices=target_channels,
        neighbor_k=args.neighbor_topk,
        metric=args.error_metric,
        model_predictions=model_preds,
    )
    summarize_records(raw_records)

    difficulty_lookup = load_difficulty_lookup(args.difficulty_path)
    aligned_rows = align_with_difficulty(raw_records, difficulty_lookup)
    if not aligned_rows:
        raise RuntimeError("No overlapping samples between error records and difficulty scores.")

    errors = np.array([row["error"] for row in aligned_rows], dtype=np.float32)
    difficulties = np.array([row["difficulty"] for row in aligned_rows], dtype=np.float32)
    model_errors = np.array([row.get("model_error", np.nan) for row in aligned_rows], dtype=np.float32)
    delta_errors = np.array([row.get("delta_error", np.nan) for row in aligned_rows], dtype=np.float32)
    corr = float(np.corrcoef(difficulties[np.isfinite(errors)], errors[np.isfinite(errors)])[0, 1]) if np.count_nonzero(np.isfinite(errors)) > 1 else float("nan")
    print(f"Aligned samples: {errors.size} | Neighbor~difficulty r={corr:.4f}")

    plot_metric_vs_difficulty(
        errors,
        difficulties,
        args.plot_dir,
        "neighbor_future_error_vs_difficulty.png",
        "Neighbor future error",
    )
    plot_metric_vs_difficulty(
        delta_errors,
        difficulties,
        args.plot_dir,
        "neighbor_minus_model_error_vs_difficulty.png",
        "Neighbor - model error",
    )
    high_mask = difficulties > 0.5
    if np.count_nonzero(high_mask) >= 3:
        subset_delta = delta_errors[high_mask]
        subset_diff = difficulties[high_mask]
        finite_subset = subset_delta[np.isfinite(subset_delta)]
        annotation = None
        if finite_subset.size > 0:
            neighbor_better = np.count_nonzero(finite_subset < 0.0)
            ratio = neighbor_better / finite_subset.size
            annotation = f"Neighbors better: {neighbor_better}/{finite_subset.size} ({ratio:.1%})"
        plot_metric_vs_difficulty(
            subset_delta,
            subset_diff,
            args.plot_dir,
            "neighbor_minus_model_error_high_difficulty.png",
            "Neighbor - model error (difficulty>0.5)",
            annotation=annotation,
        )
    else:
        print("Fewer than 3 samples exceed difficulty > 0.5; skipping high-difficulty plot.")

    if args.viz_top > 0:
        better_records = [
            row for row in raw_records
            if np.isfinite(row.get("delta_error", float("nan"))) and row["delta_error"] < 0.0
        ]
        better_records.sort(key=lambda row: row["delta_error"])
        visualize_neighbor_improvement_examples(
            builder=builder,
            records=better_records,
            neighbor_k=args.neighbor_topk,
            output_dir=args.viz_output_dir,
            model_predictions=model_preds,
            max_examples=args.viz_top,
        )



if __name__ == "__main__":
    main()
