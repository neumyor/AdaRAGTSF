"""Compute neighbor-averaged future error per test sample and correlate with sample difficulty.
"""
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

from retrieval.causal_retrieval_builder import CausalRetrievalBuilder
from tools.data_io_utils import load_prediction_bundle
from tools.difficulty_utils import (
    align_records_with_channel_difficulty,
    build_channel_difficulty_lookup,
)
from tools.error_metrics_utils import compute_sample_errors, compute_sample_channel_errors
from tools.retrieval_loader_utils import (
    build_dataloader_from_args,
    build_retrieval_builder,
    ensure_built,
)


DEFAULT_NOTEBOOK_ARGS: Dict[str, Any] = {
    "cache_dir": os.path.join(PROJECT_ROOT, "cache", "retrieval"),
    "topk": 10,
    "kb_stride": 16,
    "batch_size": 16,
    "num_workers": 4,
    "dataset": "weather",
    "sample_idx": 0,
    "channel_idx": 0,
    "tail_steps": 32,
    "subset_steps": "",
    "plot_dir": os.path.join(PROJECT_ROOT, "analysis_plots_weather", "retrieval_demo"),
}


def build_weather_args(batch_size: int, num_workers: int) -> Dict[str, Any]:
    """Reuse weather data args to match CausalRetrievalBuilder expectations."""

    return {
        "data": "custom",
        "root_path": os.path.join(PROJECT_ROOT, "data", "weather"),
        "data_path": "weather.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "batch_size": batch_size,
        "augmentation_ratio": 0.0,
        "num_workers": num_workers,
        "log_root": os.path.join(PROJECT_ROOT, "outputs", "runs", "PhaseFormerRun"),
        "inverse": False,
        "enc_in": 21,
        "dec_in": 21,
        "c_out": 21,
        "seq_len": 512,
        "label_len": 48,
        "pred_len": 96,
    }


def build_electricity_top30_args(batch_size: int, num_workers: int) -> Dict[str, Any]:
    """Configure Electricity dataset loader constrained to the first 30 channels."""

    return {
        "data": "custom",
        "root_path": os.path.join(PROJECT_ROOT, "data", "electricity"),
        "data_path": "electricity.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "batch_size": batch_size,
        "augmentation_ratio": 0.0,
        "num_workers": num_workers,
        "log_root": os.path.join(PROJECT_ROOT, "outputs", "runs", "PhaseFormerRun"),
        "inverse": False,
        "enc_in": 30,
        "dec_in": 30,
        "c_out": 30,
        "seq_len": 512,
        "label_len": 48,
        "pred_len": 96,
        "channel_limit": 30,
    }


def build_traffic_top30_args(batch_size: int, num_workers: int) -> Dict[str, Any]:
    """Configure Traffic dataset loader constrained to the first 30 channels."""

    return {
        "data": "custom",
        "root_path": os.path.join(PROJECT_ROOT, "data", "traffic"),
        "data_path": "traffic.csv",
        "features": "M",
        "target": "OT",
        "freq": "h",
        "batch_size": batch_size,
        "augmentation_ratio": 0.0,
        "num_workers": num_workers,
        "log_root": os.path.join(PROJECT_ROOT, "outputs", "runs", "PhaseFormerRun"),
        "inverse": False,
        "enc_in": 30,
        "dec_in": 30,
        "c_out": 30,
        "seq_len": 512,
        "label_len": 48,
        "pred_len": 96,
        "channel_limit": 30,
    }


def build_ettm1_args(batch_size: int, num_workers: int) -> Dict[str, Any]:
    """Configure ETTm1 dataset loader using standard 7-channel multivariate setup."""

    return {
        "data": "ETTm1",
        "root_path": os.path.join(PROJECT_ROOT, "data", "ETT"),
        "data_path": "ETTm1.csv",
        "features": "M",
        "target": "OT",
        "freq": "t",
        "batch_size": batch_size,
        "augmentation_ratio": 0.0,
        "num_workers": num_workers,
        "log_root": os.path.join(PROJECT_ROOT, "outputs", "runs", "PhaseFormerRun"),
        "inverse": False,
        "enc_in": 7,
        "dec_in": 7,
        "c_out": 7,
        "seq_len": 512,
        "label_len": 48,
        "pred_len": 96,
    }


DATASET_BUILDERS: Dict[str, Any] = {
    "weather": build_weather_args,
    "electricity_top30": build_electricity_top30_args,
    "traffic_top30": build_traffic_top30_args,
    "ettm1": build_ettm1_args,
}


def _sanitize_signature_component(value: Any) -> str:
    text = str(value)
    return text.replace("/", "_").replace("\\", "_").replace(".csv", "")


def build_retrieval_signature(data_args: Dict[str, Any], args: edict) -> str:
    dataset_piece = data_args.get("data_path") or data_args.get("data") or getattr(args, "dataset", "dataset")
    dataset_piece = _sanitize_signature_component(dataset_piece)

    tail_length: Optional[int] = None
    if args.model_type in {"tail_focus", "pacf"}:
        tail_length = getattr(args, "tail_steps", None)

    subset_piece: Optional[str] = None
    if args.model_type == "step_subset" and args.subset_steps:
        subset_piece = "subset" + "-".join(str(idx) for idx in args.subset_steps)

    fields: List[Any] = [
        dataset_piece,
        args.model_type,
        tail_length,
        subset_piece,
        f"seq{int(data_args['seq_len'])}",
        f"pred{int(data_args['pred_len'])}",
        f"c{int(data_args['enc_in'])}",
        f"topk{int(args.topk)}",
        f"stride{int(args.kb_stride)}",
    ]

    return "_".join(str(field) for field in fields if field not in (None, ""))


def build_builder_config(signature: str,
                         cache_dir: str,
                         topk: int,
                         kb_stride: int,
                         data_args: Dict[str, Any],
                         embedding_model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate run parameters into CausalRetrievalBuilder kwargs."""

    return {
        "seq_len": int(data_args["seq_len"]),
        "pred_len": int(data_args["pred_len"]),
        "channels": int(data_args["enc_in"]),
        "signature": signature,
        "cache_dir": cache_dir,
        "topk": int(topk),
        "kb_stride": int(kb_stride),
        "retrieval_target": "values",
        "retrieval_backend": "faiss_v4",
        "cache_payload": "analysis",
        "retrieval_backend_params": {
            "index": "flat",
            "strict_history_only": False,
            "strict_timestamp_filter": True,
        },
        "normalize_embeddings": False,
        "embedding_model": embedding_model_cfg,
    }


def load_datasets(data_args: Dict[str, Any]):
    """Instantiate the weather datasets via the shared data provider."""

    train_set, _ = build_dataloader_from_args(data_args, "train")
    val_set, _ = build_dataloader_from_args(data_args, "val")
    test_set, _ = build_dataloader_from_args(data_args, "test")
    return train_set, val_set, test_set


def parse_subset_steps(raw: str) -> List[int]:
    if not raw:
        return []
    tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
    return [int(tok) for tok in tokens]


def load_args_from_edict(config: Optional[Dict[str, Any]]) -> edict:
    """Load CausalRetrievalBuilder args from dict/EasyDict (shared with notebooks)."""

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
    """Spin up CausalRetrievalBuilder and weather datasets using shared helpers."""

    args = load_args_from_edict(config)
    dataset_key = args.dataset
    builder_fn = DATASET_BUILDERS.get(dataset_key)
    if builder_fn is None:
        raise ValueError(f"Unsupported dataset '{dataset_key}'. Valid options: {sorted(DATASET_BUILDERS)}")

    data_args = builder_fn(batch_size=args.batch_size, num_workers=args.num_workers)

    print(f"Loading {dataset_key} datasets...")
    train_set, val_set, test_set = load_datasets(data_args)

    model_config: Dict[str, Any] = {"type": args.model_type}
    if args.model_type == "tail_focus" or args.model_type == "pacf":
        model_config["keep_steps"] = args.tail_steps
    if args.model_type == "step_subset":
        if not args.subset_steps:
            raise ValueError("step_subset model_type requires subset_steps input")
        model_config["indices"] = args.subset_steps
    if args.model_type == "pacf":
        model_config["data_config"] = {
            "data": data_args.get("data"),
            "root_path": data_args.get("root_path"),
            "data_path": data_args.get("data_path"),
            "features": data_args.get("features"),
            "target": data_args.get("target"),
            "freq": data_args.get("freq"),
            "seq_len": int(data_args.get("seq_len", 0)),
            "label_len": int(data_args.get("label_len", 0)),
            "pred_len": int(data_args.get("pred_len", 0)),
            "batch_size": data_args.get("batch_size", args.batch_size),
            "num_workers": data_args.get("num_workers", args.num_workers),
            "augmentation_ratio": data_args.get("augmentation_ratio", 0.0),
            "channel_limit": data_args.get("channel_limit", data_args.get("enc_in", -1)),
            "split": "train",
        }

    signature = build_retrieval_signature(data_args, args)
    builder_config = build_builder_config(
        signature=signature,
        cache_dir=args.cache_dir,
        topk=args.topk,
        kb_stride=args.kb_stride,
        data_args=data_args,
        embedding_model_cfg=model_config,
    )

    print("Building retrieval caches (reuse if available)...")
    builder = build_retrieval_builder(builder_config, model=None)
    ensure_built(builder, (train_set, val_set, test_set))

    return builder, train_set, val_set, test_set


def _tensor_to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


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


def load_model_predictions(result_dir: str, expected_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load model test predictions/targets/indices and ensure they align with dataset length."""

    preds, trues, indices = load_prediction_bundle(result_dir, "test")
    if preds.shape[0] != expected_len:
        raise ValueError(
            f"Prediction batch size {preds.shape[0]} does not match dataset len {expected_len}."
            " Ensure the provided result_dir corresponds to the same splitter.")
    return preds.astype(np.float32), trues.astype(np.float32), indices.astype(np.int64)


def compute_neighbor_future_errors(builder: CausalRetrievalBuilder,
                                   test_dataset: Any,
                                   channel_indices: List[int],
                                   neighbor_k: int,
                                   metric: str,
                                   model_predictions: Optional[np.ndarray] = None,
                                   model_channel_errors: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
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
                err = float(compute_sample_errors(mean_future, sample_future, metric=metric))
            else:
                err = float("nan")
            model_err = float("nan")
            model_err = float(model_channel_errors[sample_idx, channel_idx])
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



def summarize_records(records: List[Dict[str, Any]]) -> None:
    total = len(records)
    finite_neighbor = [row["error"] for row in records if np.isfinite(row["error"])]
    finite_model = [row["model_error"] for row in records if np.isfinite(row.get("model_error", float("nan")))]
    if not finite_neighbor:
        print("No finite errors were computed.")
        return
    finite = len(finite_neighbor)
    print(
        f"Computed errors for {total} sample-channel pairs | finite={finite} ({finite / max(total, 1):.1%}) | "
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
                              annotation: Optional[str] = None,
                              legend_label: Optional[str] = None) -> Optional[Path]:
    mask = np.isfinite(metric_values) & np.isfinite(difficulties)
    if np.count_nonzero(mask) < 3:
        print(f"Skipping plot '{filename}' due to insufficient finite samples.")
        return None
    filtered_metrics = metric_values[mask]
    filtered_difficulty = difficulties[mask]
    corr = float(np.corrcoef(filtered_difficulty, filtered_metrics)[0, 1]) if filtered_metrics.size > 1 else float("nan")
    title_with_corr = f"{title} vs difficulty | r={corr:.3f}"
    if annotation:
        title_with_corr = f"{title_with_corr} ({annotation})"
    out_path = Path(output_dir) / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(filtered_difficulty, filtered_metrics, s=12, alpha=0.65, edgecolors="none")
    if legend_label:
        ax.scatter([], [], alpha=0.0, label=legend_label)
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_title(title_with_corr)
    ax.set_xlabel("Difficulty score")
    ax.set_ylabel(title)
    ax.grid(True, linestyle="--", alpha=0.25)
    if legend_label:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {title} scatter to {out_path} (r={corr:.4f})")
    return out_path


def visualize_neighbor_improvement_examples(builder: CausalRetrievalBuilder,
                                            records: List[Dict[str, Any]],
                                            neighbor_k: int,
                                            output_dir: str,
                                            model_predictions: Optional[np.ndarray],
                                            max_examples: int,
                                            scatter_difficulties: Optional[np.ndarray] = None,
                                            scatter_delta_errors: Optional[np.ndarray] = None,
                                            difficulty_lookup: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None) -> None:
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

        fig, axes = plt.subplots(3, 1, figsize=(8, 9), gridspec_kw={"height_ratios": [2.2, 2.2, 1.2]})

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
        axes[1].plot(time_future, model_future, color="#1B9E77", linewidth=1.5, label="model pred")
        axes[1].plot(time_future, sample_future, color="#000000", linewidth=1.5, linestyle="--", label="ground truth")
        axes[1].set_title("Future (shape-normalized)")
        axes[1].set_xlabel("Future step")
        axes[1].set_ylabel("normalized value")
        axes[1].grid(True, linestyle="--", alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=8)

        scatter_ax = axes[2]
        highlight = None
        if difficulty_lookup is not None:
            highlight = difficulty_lookup.get((sample_idx, channel_idx))
        if (
            highlight is not None
            and scatter_difficulties is not None
            and scatter_delta_errors is not None
            and np.isfinite(highlight[0])
            and np.isfinite(highlight[1])
        ):
            scatter_ax.scatter(
                scatter_difficulties,
                scatter_delta_errors,
                s=10,
                color="#B0BEC5",
                alpha=0.35,
                edgecolors="none",
                label="all samples",
            )
            scatter_ax.scatter(
                [highlight[0]],
                [highlight[1]],
                color="#D81B60",
                marker="*",
                s=120,
                label="current sample",
            )
            scatter_ax.axhline(0.0, color="#777777", linestyle="--", linewidth=1.0)
            scatter_ax.set_title("Neighbor - model error vs difficulty (context)")
            scatter_ax.set_xlabel("Difficulty score")
            scatter_ax.set_ylabel("Delta error")
            scatter_ax.grid(True, linestyle="--", alpha=0.25)
            scatter_ax.legend(loc="upper right", fontsize=8)
        else:
            scatter_ax.text(0.5, 0.5, "No difficulty record available", ha="center", va="center")
            scatter_ax.set_axis_off()

        fig.suptitle(
            f"sample {sample_idx} | channel {channel_idx} | neighbor_err={record['error']:.4f} | model_err={record['model_error']:.4f}",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = out_dir / f"rank{rank}_sample{sample_idx}_ch{channel_idx}.png"
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        print(f"Saved qualitative comparison to {out_path}")

def check_dataset_alignment(test_dataset: Any,
                            indices: np.ndarray,
                            trues: np.ndarray,
                            sample_count: int = 8,
                            atol: float = 1e-5) -> None:
    """Randomly sample dataset entries to verify test_true rows match provider outputs."""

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
    parser.add_argument("--cache-dir", default=os.path.join(PROJECT_ROOT, "cache", "retrieval"),
                        help="Directory to store/reuse retrieval caches")
    parser.add_argument("--topk", type=int, default=5, help="Top-k neighbors to store in retrieval caches")
    parser.add_argument("--kb-stride", type=int, default=4, help="Stride for knowledge base subsampling")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for weather dataloader")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--dataset", choices=list(DATASET_BUILDERS.keys()), default="weather",
                        help="Dataset configuration to analyze")
    parser.add_argument("--model-type", choices=["full_sequence", "tail_focus", "pacf"],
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
                                              "Weather_test_phaseformer_channel_difficulty.npz"),
                        help="NPZ file containing per-channel difficulty (indices + channel matrix)")
    parser.add_argument("--plot-dir", default=os.path.join(PROJECT_ROOT, "logs", "retrieval_analysis"),
                        help="Directory to save scatter plot output")
    parser.add_argument("--result-dir", default=None,
                        help="Directory containing test_pred.npy/test_indices.npy for the model to compare against neighbor averages")
    parser.add_argument("--alignment-samples", type=int, default=128,
                        help="Number of random samples to check when --verify-alignment is enabled")
    parser.add_argument("--viz-top", type=int, default=5,
                        help="Visualize this many neighbor-better channel samples (0 disables qualitative plots)")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()

    builder_cfg = edict({
        "cache_dir": args.cache_dir,
        "topk": args.topk,
        "model_type": args.model_type,
        "kb_stride": args.kb_stride,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "dataset": args.dataset,
        "tail_steps": args.tail_steps,
        "subset_steps": args.subset_steps,
    })

    builder, _, _, test_set = get_retrieval_builder(builder_cfg)
    if args.channel_idx >= 0:
        target_channels = [int(args.channel_idx)]
    else:
        target_channels = list(range(int(builder.channels)))

    model_preds = None
    test_trues = None
    test_indices = None
    model_channel_errors = None
    if args.result_dir:
        model_preds, test_trues, test_indices = load_model_predictions(
            args.result_dir,
            expected_len=len(test_set),
        )
        model_channel_errors = compute_sample_channel_errors(
            model_preds, test_trues, metric=args.error_metric
        )
        check_dataset_alignment(
            test_dataset=test_set,
            indices=test_indices,
            trues=test_trues,
            sample_count=args.alignment_samples,
        )

    print("Computing neighbor-averaged future errors ...")
    raw_records = compute_neighbor_future_errors(
        builder=builder,
        test_dataset=test_set,
        channel_indices=target_channels,
        neighbor_k=args.neighbor_topk,
        metric=args.error_metric,
        model_predictions=model_preds,
        model_channel_errors=model_channel_errors,
    )
    summarize_records(raw_records)

    difficulty_lookup = build_channel_difficulty_lookup(args.difficulty_path)
    aligned_rows = align_records_with_channel_difficulty(raw_records, difficulty_lookup)
    if not aligned_rows:
        raise RuntimeError("No overlapping samples between error records and difficulty scores.")

    errors = np.array([row["error"] for row in aligned_rows], dtype=np.float32)
    difficulties = np.array([row["difficulty"] for row in aligned_rows], dtype=np.float32)
    model_errors = np.array([row.get("model_error", np.nan) for row in aligned_rows], dtype=np.float32)
    delta_errors = np.array([row.get("delta_error", np.nan) for row in aligned_rows], dtype=np.float32)
    corr = float(np.corrcoef(difficulties[np.isfinite(errors)], errors[np.isfinite(errors)])[0, 1]) if np.count_nonzero(np.isfinite(errors)) > 1 else float("nan")
    print(f"Aligned sample-channel pairs: {errors.size} | Neighbor~difficulty r={corr:.4f}")

    difficulty_delta_lookup: Dict[Tuple[int, int], Tuple[float, float]] = {
        (int(row["sample_idx"]), int(row["channel_idx"])): (float(row["difficulty"]), float(row.get("delta_error", float("nan"))))
        for row in aligned_rows
        if np.isfinite(row.get("difficulty", float("nan"))) and np.isfinite(row.get("delta_error", float("nan")))
    }

    finite_delta = delta_errors[np.isfinite(delta_errors)]
    neighbor_ratio_label = None
    if finite_delta.size > 0:
        neighbor_better = np.count_nonzero(finite_delta < 0.0)
        ratio = neighbor_better / finite_delta.size
        neighbor_ratio_label = f"Neighbor Mean better than Model Prediction: {ratio * 100:.1f}%"

    plot_metric_vs_difficulty(
        errors,
        difficulties,
        args.plot_dir,
        "neighbor_future_error_vs_difficulty.png",
        "Neighbor future error (per-channel)",
    )
    plot_metric_vs_difficulty(
        delta_errors,
        difficulties,
        args.plot_dir,
        "neighbor_minus_model_error_vs_difficulty.png",
        "Neighbor - model error (per-channel)",
        legend_label=neighbor_ratio_label,
    )
    high_mask = difficulties > 0.7
    if np.count_nonzero(high_mask) >= 3:
        subset_delta = delta_errors[high_mask]
        subset_diff = difficulties[high_mask]
        finite_subset = subset_delta[np.isfinite(subset_delta)]
        annotation = None
        subset_ratio_label = None
        if finite_subset.size > 0:
            neighbor_better = np.count_nonzero(finite_subset < 0.0)
            ratio = neighbor_better / finite_subset.size
            annotation = f"Neighbors better: {neighbor_better}/{finite_subset.size} ({ratio:.1%})"
            subset_ratio_label = f"Neighbors Mean Better Than Model Prediction: {ratio * 100:.1f}%"
        plot_metric_vs_difficulty(
            subset_delta,
            subset_diff,
            args.plot_dir,
            "neighbor_minus_model_error_high_difficulty.png",
            "Neighbor - model error (difficulty>0.5, per-channel)",
            annotation=annotation,
            legend_label=subset_ratio_label,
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
            output_dir=args.plot_dir,
            model_predictions=model_preds,
            max_examples=args.viz_top,
            scatter_difficulties=difficulties,
            scatter_delta_errors=delta_errors,
            difficulty_lookup=difficulty_delta_lookup,
        )



if __name__ == "__main__":
    main()
