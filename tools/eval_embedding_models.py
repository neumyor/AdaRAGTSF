#!/usr/bin/env python3
"""Evaluate retrieval embedding variants via top-k neighbor forecasting."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from data_provider.data_factory import data_provider
from retrieval.embedding_model_factory import build_embedding_model
from retrieval.retrieval_builder_v2 import RetrievalBuilder

SUPPORTED_EMBEDDINGS = ("full_sequence", "tail_focus", "pacf")


@dataclass
class EmbeddingVariant:
    name: str
    config: Dict[str, Any]
    signature_suffix: str


@dataclass
class EvaluationRecord:
    name: str
    signature: str
    metrics: Dict[str, Dict[str, float]]
    build_seconds: float
    used_cache: bool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test embedding models from embedding_model_factory by comparing top-k neighbor means against futures."
    )

    # Dataset options
    ds = parser.add_argument_group("Dataset")
    ds.add_argument("--data", type=str, required=True, help="Dataset key registered in data_provider (e.g., custom, ETTh1).")
    ds.add_argument("--root-path", type=str, required=True, help="Root folder that contains the dataset file.")
    ds.add_argument("--data-path", type=str, required=True, help="Relative path to the dataset CSV file from root_path.")
    ds.add_argument("--features", type=str, default="MS", choices=["M", "S", "MS"], help="Feature setting passed to datasets.")
    ds.add_argument("--target", type=str, default="OT", help="Target column name for Dataset_Custom.")
    ds.add_argument("--freq", type=str, default="h", help="Sampling frequency flag used by dataset loaders.")
    ds.add_argument("--seq-len", type=int, required=True, help="History window length.")
    ds.add_argument("--label-len", type=int, default=48, help="Decoder label length (unused but required by dataset).")
    ds.add_argument("--pred-len", type=int, required=True, help="Forecast horizon length.")
    ds.add_argument("--enc-in", type=int, required=True, help="Number of encoder channels to keep.")
    ds.add_argument("--batch-size", type=int, default=32, help="Mini-batch size used when instantiating datasets.")
    ds.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count for dataset creation.")
    ds.add_argument("--embed", type=str, default="timeF", help="Time encoding mode passed to datasets (timeF/raw/etc).")
    ds.add_argument("--channel-limit", type=int, default=-1, help="Optional limit on channels loaded by Dataset_Custom (-1 keeps all).")
    ds.add_argument("--augmentation-ratio", type=float, default=0.0, help="Augmentation ratio forwarded to datasets (if supported).")

    # Retrieval builder options
    rb = parser.add_argument_group("Retrieval Builder")
    rb.add_argument("--topk", type=int, default=5, help="Top-k neighbors stored in retrieval caches (default 5 as requested).")
    rb.add_argument("--kb-stride", type=int, default=1, help="Stride applied when constructing the train corpus.")
    rb.add_argument("--normalize-embeddings", action="store_true", help="Apply z-score normalization over embedding dim before FAISS.")
    rb.add_argument("--normalize-eps", type=float, default=1e-6, help="Epsilon used during embedding normalization.")
    rb.add_argument("--max-encode-batch", type=int, default=512, help="Chunk size while encoding corpus/query tensors.")
    rb.add_argument("--retrieval-target", type=str, default="values", choices=["values", "futures"], help="Whether FAISS indexes values or futures.")
    rb.add_argument("--cache-dir", type=str, default="./cache/retrieval", help="Directory where RetrievalBuilder caches are stored.")
    rb.add_argument("--signature-prefix", type=str, default="", help="Optional prefix prepended to the PosEmbRA-style signature.")
    rb.add_argument("--force-rebuild", action="store_true", help="Delete cached tensors for each signature before building.")

    # Evaluation options
    ev = parser.add_argument_group("Evaluation")
    ev.add_argument("--eval-splits", type=str, nargs="+", default=["test"], help="Dataset splits to score (train/valid/test).")
    ev.add_argument("--embedding-types", type=str, nargs="+", choices=SUPPORTED_EMBEDDINGS, default=list(SUPPORTED_EMBEDDINGS), help="Subset of embedding variants to evaluate.")
    ev.add_argument("--output-json", type=str, default=None, help="Optional path to a JSON file where metrics will be saved.")

    # Step subset controls
    step = parser.add_argument_group("StepSubset Embedding")
    step.add_argument("--step-subset-indices", type=int, nargs="+", default=None, help="Explicit timestep indices for step_subset (0-based).")
    step.add_argument("--step-subset-count", type=int, default=16, help="If indices not provided, evenly sample this many positions.")

    # Tail focus controls
    tail = parser.add_argument_group("TailFocus Embedding")
    tail.add_argument("--tail-keep-steps", type=int, default=32, help="Number of latest timesteps kept by tail_focus embedding.")

    # PACF controls
    pacf = parser.add_argument_group("PACF Embedding")
    pacf.add_argument("--pacf-conf-level", type=float, default=0.95, help="Confidence level for PACF significance threshold.")
    pacf.add_argument("--pacf-acf-threshold", type=float, default=None, help="Optional manual ACF threshold overriding default heuristic.")
    pacf.add_argument("--pacf-max-lag", type=int, default=None, help="Maximum lag examined during PACF/ACF computation.")
    pacf.add_argument("--pacf-delta", type=int, default=1, help="Local neighborhood width around detected structural periods.")
    pacf.add_argument("--pacf-min-period", type=int, default=2, help="Minimum lag considered when identifying seasonal structure.")
    pacf.add_argument("--pacf-local-span", type=int, default=4, help="Default local span when no significant PACF lags are found.")
    pacf.add_argument("--pacf-jitter", type=float, default=1e-3, help="Diagonal jitter added before inverting covariance blocks.")
    pacf.add_argument("--pacf-split", type=str, default="train", help="Dataset split used to fit PACF statistics (train/valid/test).")

    return parser.parse_args()


def _make_data_namespace(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        data=args.data,
        root_path=args.root_path,
        data_path=args.data_path,
        features=args.features,
        target=args.target,
        freq=args.freq,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        embed=args.embed,
        channel_limit=args.channel_limit,
        augmentation_ratio=args.augmentation_ratio,
    )


def _load_datasets(data_args: SimpleNamespace) -> Tuple[Any, Any, Any]:
    train_data, _ = data_provider(data_args, "train")
    valid_data, _ = data_provider(data_args, "val")
    test_data, _ = data_provider(data_args, "test")
    return train_data, valid_data, test_data


def _sanitize_signature_field(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    text = text.replace(os.sep, "_").replace("/", "_").replace("\\", "_")
    return text.replace(".csv", "")


def _evenly_spaced_indices(seq_len: int, count: int) -> List[int]:
    count = max(1, min(count, seq_len))
    step = max(seq_len / float(count), 1.0)
    picks = sorted({min(seq_len - 1, int(round(i * step))) for i in range(count)})
    if not picks:
        return list(range(min(seq_len, count)))
    return picks


def _build_embedding_variants(args: argparse.Namespace, data_args: SimpleNamespace) -> List[EmbeddingVariant]:
    enabled = {name.lower() for name in args.embedding_types}
    variants: List[EmbeddingVariant] = []

    if "full_sequence" in enabled:
        variants.append(EmbeddingVariant(
            name="full_sequence",
            config={"type": "full_sequence"},
            signature_suffix="fullseq",
        ))

    if "tail_focus" in enabled:
        variants.append(EmbeddingVariant(
            name="tail_focus",
            config={"type": "tail_focus", "keep_steps": args.tail_keep_steps},
            signature_suffix=f"tail{args.tail_keep_steps}",
        ))

    if "step_subset" in enabled:
        if args.step_subset_indices:
            subset_indices = [int(x) for x in args.step_subset_indices]
        else:
            subset_indices = _evenly_spaced_indices(args.seq_len, args.step_subset_count)
        variants.append(EmbeddingVariant(
            name="step_subset",
            config={"type": "step_subset", "indices": subset_indices},
            signature_suffix=f"subset{len(subset_indices)}",
        ))

    if "pacf" in enabled:
        pacf_data_dict = vars(data_args).copy()
        pacf_data_dict["split"] = args.pacf_split
        pacf_ns = SimpleNamespace(**pacf_data_dict)
        variants.append(EmbeddingVariant(
            name="pacf",
            config={
                "type": "pacf",
                "data_config": pacf_ns,
                "pacf_conf_level": args.pacf_conf_level,
                "acf_threshold": args.pacf_acf_threshold,
                "max_lag": args.pacf_max_lag,
                "delta": args.pacf_delta,
                "min_period": args.pacf_min_period,
                "default_local_span": args.pacf_local_span,
                "jitter": args.pacf_jitter,
            },
            signature_suffix=f"pacf{args.pacf_split}",
        ))

    return variants


def _build_signature(args: argparse.Namespace, variant: EmbeddingVariant) -> str:
    tail_len: Optional[int] = args.tail_keep_steps if variant.name == "tail_focus" else None
    signature_fields: List[Optional[str]] = [
        _sanitize_signature_field(args.data_path),
        variant.name,
        tail_len,
        f"seq{args.seq_len}",
        f"pred{args.pred_len}",
        f"c{args.enc_in}",
        f"topk{args.topk}",
        f"stride{args.kb_stride}",
    ]

    parts = [str(f) for f in signature_fields if f not in (None, "")]
    if args.signature_prefix:
        parts.insert(0, args.signature_prefix)

    need_suffix = variant.name not in {"full_sequence", "tail_focus"}
    if variant.name == "pacf" and str(args.pacf_split).lower() in {"train", "training", "default"}:
        need_suffix = False
    if need_suffix and variant.signature_suffix:
        parts.append(variant.signature_suffix)

    return "_".join(parts)


def _purge_cache(signature: str, cache_dir: str) -> None:
    kb_files = [f"{signature}_kb_train.pt", f"{signature}_kb_valid.pt", f"{signature}_kb_test.pt"]
    retr_files = [f"{signature}_retr_train.pt", f"{signature}_retr_valid.pt", f"{signature}_retr_test.pt"]
    for name in (*kb_files, *retr_files):
        path = Path(cache_dir) / name
        if path.exists():
            path.unlink()


def _mean_neighbors(train_futures: np.ndarray, nn_idx: np.ndarray) -> np.ndarray:
    channels, num_samples, topk = nn_idx.shape
    pred = np.zeros((num_samples, train_futures.shape[1], channels), dtype=np.float32)
    for c in range(channels):
        idx = nn_idx[c]
        valid = idx >= 0
        safe_idx = np.where(valid, idx, 0)
        neighbors = train_futures[safe_idx, :, c]
        neighbors = neighbors * valid[:, :, None]
        counts = valid.sum(axis=1, keepdims=True).astype(np.float32)
        counts[counts == 0] = 1.0
        pred[:, :, c] = neighbors.sum(axis=1) / counts
    return pred


def _compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    diff = pred - target
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    return {"mse": mse, "mae": mae}


def _normalize_split_name(name: str) -> str:
    lookup = {"train": "train", "valid": "valid", "validation": "valid", "val": "valid", "test": "test"}
    key = name.lower()
    if key not in lookup:
        raise ValueError(f"Unknown split '{name}'. Use one of: train/valid/test.")
    return lookup[key]


def _evaluate_variant(
    args: argparse.Namespace,
    variant: EmbeddingVariant,
    datasets: Tuple[Any, Any, Any],
) -> EvaluationRecord:
    signature = _build_signature(args, variant)
    if args.force_rebuild:
        _purge_cache(signature, args.cache_dir)

    embedding_model = build_embedding_model(dict(variant.config), seq_len=args.seq_len)
    rb_config = {
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "channels": int(args.enc_in),
        "topk": args.topk,
        "kb_stride": args.kb_stride,
        "normalize_embeddings": args.normalize_embeddings,
        "normalize_eps": args.normalize_eps,
        "max_encode_batch": args.max_encode_batch,
        "cache_dir": args.cache_dir,
        "signature": signature,
        "retrieval_target": args.retrieval_target,
    }

    builder = RetrievalBuilder(rb_config, embedding_model)
    start = time.time()
    train_data, valid_data, test_data = datasets
    builder.build_if_needed(train_data, valid_data, test_data)
    elapsed = time.time() - start
    used_cache = builder.retrievers is None

    metrics: Dict[str, Dict[str, float]] = {}
    train_futures = builder.kb_dict["train"]["futures"].detach().cpu().numpy()
    for split_name in args.eval_splits:
        split_key = _normalize_split_name(split_name)
        nn_store = builder.retrieval_dict.get(split_key)
        if nn_store is None:
            raise RuntimeError(f"Retrieval indices for split '{split_key}' are unavailable")
        nn_idx = nn_store["nn_time_idx"]
        targets = builder.kb_dict[split_key]["futures"].detach().cpu().numpy()
        preds = _mean_neighbors(train_futures, nn_idx)
        metrics[split_key] = _compute_metrics(preds, targets)

    return EvaluationRecord(
        name=variant.name,
        signature=signature,
        metrics=metrics,
        build_seconds=elapsed,
        used_cache=used_cache,
    )


def _format_table(records: Sequence[EvaluationRecord], splits: Sequence[str]) -> str:
    split_keys = [_normalize_split_name(s) for s in splits]
    header = ["Embedding", "Signature", "Build(s)"]
    for split in split_keys:
        header.extend([f"{split.upper()} MSE", f"{split.upper()} MAE"])
    rows = [header]
    for rec in records:
        row = [rec.name, rec.signature, f"{rec.build_seconds:.1f}{'*' if rec.used_cache else ''}"]
        for split in split_keys:
            split_metrics = rec.metrics.get(split, {"mse": np.nan, "mae": np.nan})
            row.append(f"{split_metrics['mse']:.6f}")
            row.append(f"{split_metrics['mae']:.6f}")
        rows.append(row)

    col_widths = [max(len(str(row[i])) for row in rows) for i in range(len(header))]
    lines = []
    for row in rows:
        pieces = [str(cell).ljust(col_widths[idx]) for idx, cell in enumerate(row)]
        lines.append(" | ".join(pieces))
    return "\n".join(lines)


def _save_json(records: Sequence[EvaluationRecord], path: str) -> None:
    payload = []
    for rec in records:
        payload.append(
            {
                "embedding": rec.name,
                "signature": rec.signature,
                "build_seconds": rec.build_seconds,
                "used_cache": rec.used_cache,
                "metrics": rec.metrics,
            }
        )
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def main() -> None:
    args = _parse_args()
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    data_args = _make_data_namespace(args)
    datasets = _load_datasets(data_args)
    variants = _build_embedding_variants(args, data_args)
    if not variants:
        raise SystemExit("No embedding variants selected. Check --embedding-types.")

    records: List[EvaluationRecord] = []
    for variant in variants:
        print(f"\n==== Evaluating {variant.name} ====")
        record = _evaluate_variant(args, variant, datasets)
        records.append(record)
        for split_name, split_metrics in record.metrics.items():
            print(f"{variant.name} [{split_name}] -> MSE: {split_metrics['mse']:.6f}, MAE: {split_metrics['mae']:.6f}")

    print("\nSummary (build time * denotes cache hit):")
    print(_format_table(records, args.eval_splits))

    if args.output_json:
        _save_json(records, args.output_json)
        print(f"Saved metrics to {args.output_json}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
