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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

from data_provider.data_factory import data_provider
from retrieval.embedding_model_factory import build_embedding_model
from retrieval.causal_retrieval_builder import CausalRetrievalBuilder

SUPPORTED_EMBEDDINGS = ("full_sequence", "tail_focus", "pacf", "weighted")


@dataclass
class EmbeddingVariant:
    name: str
    config: Optional[Dict[str, Any]] = None
    signature_suffix: str = ""


@dataclass
class EvaluationRecord:
    name: str
    signature: str
    metrics: Dict[str, Dict[str, float]]
    build_seconds: float
    used_cache: bool


def _parse_cli_args() -> argparse.Namespace:
    """Parse CLI arguments to locate the YAML configuration file."""
    parser = argparse.ArgumentParser(
        description="Test embedding models from embedding_model_factory by comparing top-k neighbor means against futures using a YAML config."
    )
    parser.add_argument("--config", type=str, help="Path to YAML config defining all required parameters.")
    return parser.parse_args()



def _section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Return a mapped subsection from the raw YAML config or an empty mapping."""
    raw = config.get(name)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return raw


def _required(section: Dict[str, Any], section_name: str, key: str) -> Any:
    """Ensure that the requested key exists when a config section requires a value."""
    if key not in section or section[key] is None:
        raise ValueError(f"Missing required key '{key}' in section '{section_name}' of config.")
    return section[key]


def _load_yaml_config(path: Path) -> argparse.Namespace:
    """Load configuration from YAML and translate it into the same Namespace our old CLI produced."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fp:
        raw_config = yaml.safe_load(fp)
    if raw_config is None:
        raw_config = {}

    dataset = _section(raw_config, "dataset")
    retrieval = _section(raw_config, "retrieval")
    evaluation = _section(raw_config, "evaluation")

    def _maybe_list(value: Any, default: List[str]) -> List[str]:
        if value is None:
            return default
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return value
        raise ValueError("Expected a list or string for list-valued config entries.")

    eval_splits = _maybe_list(evaluation.get("eval_splits", ["test"]), ["test"])
    model_entries = evaluation.get("models")
    if not model_entries:
        raise ValueError("evaluation.models must be provided as a non-empty list of model configs")
    if not isinstance(model_entries, list):
        raise ValueError("evaluation.models must be a list of model config dictionaries")

    model_specs: List[Dict[str, Any]] = []
    for idx, entry in enumerate(model_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Model entry at index {idx} must be a dictionary")
        if "type" not in entry:
            raise ValueError(f"Model entry at index {idx} is missing required 'type' field")
        spec = dict(entry)
        spec["type"] = str(spec["type"]).lower()
        if spec["type"] not in SUPPORTED_EMBEDDINGS:
            raise ValueError(
                f"Unsupported embedding type '{spec['type']}' at index {idx}. Supported: {SUPPORTED_EMBEDDINGS}"
            )
        model_specs.append(spec)

    args = SimpleNamespace(
        data=_required(dataset, "dataset", "data"),
        root_path=_required(dataset, "dataset", "root_path"),
        data_path=_required(dataset, "dataset", "data_path"),
        features=dataset.get("features", "MS"),
        target=dataset.get("target", "OT"),
        freq=dataset.get("freq", "h"),
        seq_len=_required(dataset, "dataset", "seq_len"),
        label_len=dataset.get("label_len", 48),
        pred_len=_required(dataset, "dataset", "pred_len"),
        enc_in=_required(dataset, "dataset", "enc_in"),
        batch_size=dataset.get("batch_size", 32),
        num_workers=dataset.get("num_workers", 4),
        embed=dataset.get("embed", "timeF"),
        channel_limit=dataset.get("channel_limit", -1),
        augmentation_ratio=dataset.get("augmentation_ratio", 0.0),
        topk=retrieval.get("topk", 5),
        kb_stride=retrieval.get("kb_stride", 1),
        normalize_embeddings=retrieval.get("normalize_embeddings", False),
        normalize_eps=retrieval.get("normalize_eps", 1e-6),
        max_encode_batch=retrieval.get("max_encode_batch", 512),
        retrieval_target=retrieval.get("retrieval_target", "values"),
        cache_dir=retrieval.get("cache_dir", "./cache/retrieval"),
        signature_prefix=retrieval.get("signature_prefix", ""),
        force_rebuild=retrieval.get("force_rebuild", False),
        eval_splits=eval_splits,
        output_json=evaluation.get("output_json", None),
        model_specs=model_specs,
    )

    return argparse.Namespace(**vars(args))


def _make_data_namespace(args: argparse.Namespace) -> SimpleNamespace:
    """Prepare a subset of args for dataset creation, mirroring the expectations of data_provider."""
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
    """Instantiate the train/valid/test datasets from the shared factory interface."""
    train_data, _ = data_provider(data_args, "train")
    valid_data, _ = data_provider(data_args, "val")
    test_data, _ = data_provider(data_args, "test")
    return train_data, valid_data, test_data


def _sanitize_signature_field(value: Optional[Any]) -> Optional[str]:
    """Clean filesystem values before they become part of the retrieval signature."""
    if value is None:
        return None
    text = str(value)
    text = text.replace(os.sep, "_").replace("/", "_").replace("\\", "_")
    return text.replace(".csv", "")

def _namespace_to_dict(ns: SimpleNamespace) -> Dict[str, Any]:
    """Convert a SimpleNamespace back into a plain dict for downstream configs."""
    return dict(vars(ns))


def _build_embedding_variants(args: argparse.Namespace) -> List[EmbeddingVariant]:
    """Materialize the requested embedding variants together with their custom configs."""
    variants: List[EmbeddingVariant] = []
    base_data_ns = _make_data_namespace(args)

    for idx, spec in enumerate(args.model_specs):
        model_type = spec["type"]
        signature_suffix = str(spec.get("signature_suffix", ""))

        if model_type == "full_sequence":
            variants.append(EmbeddingVariant(name="full_sequence", config={"type": "full_sequence"}, signature_suffix=signature_suffix))
            continue

        if model_type == "tail_focus":
            keep_steps = int(spec.get("keep_steps", 32))
            config = {"type": "tail_focus", "keep_steps": keep_steps}
            variants.append(EmbeddingVariant(name="tail_focus", config=config, signature_suffix=signature_suffix))
            continue

        if model_type == "pacf":
            split = str(spec.get("split", "train"))
            pacf_data_dict = _namespace_to_dict(base_data_ns)
            pacf_data_dict["split"] = split
            config = {
                "type": "pacf",
                "data_config": pacf_data_dict,
                "pacf_conf_level": float(spec.get("conf_level", 0.95)),
                "acf_threshold": spec.get("acf_threshold"),
                "max_lag": spec.get("max_lag"),
                "delta": int(spec.get("delta", 1)),
                "min_period": int(spec.get("min_period", 2)),
                "default_local_span": int(spec.get("local_span", 4)),
                "jitter": float(spec.get("jitter", 1e-3)),
                "split_label": split,
            }
            suffix = signature_suffix or f"pacf{split}"
            variants.append(EmbeddingVariant(name="pacf", config=config, signature_suffix=suffix))
            continue

        if model_type == "weighted":
            split = str(spec.get("split", "train"))
            metric = str(spec.get("metric", "ACF"))
            weighted_data_dict = _namespace_to_dict(base_data_ns)
            weighted_data_dict["split"] = split
            config = {
                "type": "weighted",
                "data_config": weighted_data_dict,
                "metric": metric,
            }
            variants.append(EmbeddingVariant(name="weighted", config=config, signature_suffix=signature_suffix or metric.lower()))
            continue

        raise ValueError(f"Unsupported embedding type '{model_type}' found in model specs at index {idx}.")

    return variants


def _build_signature(args: argparse.Namespace, variant: EmbeddingVariant) -> str:
    """Build a unique retrieval signature by combining dataset, builder, and variant knobs."""
    if variant.name == "weighted":
        return "_".join(_weighted_signature_parts(args, variant))

    parts = _default_signature_parts(args, variant)
    if args.signature_prefix:
        parts.insert(0, args.signature_prefix)

    need_suffix = variant.name not in {"full_sequence", "tail_focus"}
    if variant.name == "pacf":
        split_label = str(variant.config.get("split_label", "")).lower()
        if split_label in {"train", "training", "default"}:
            need_suffix = False
    if need_suffix and variant.signature_suffix:
        parts.append(variant.signature_suffix)

    return "_".join(parts)


def _mean_neighbors(train_futures: np.ndarray, nn_idx: np.ndarray) -> np.ndarray:
    """Average top-k neighbors from the retrieval cache to produce forecasts."""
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
    """Return MSE and MAE metrics comparing predictions to the ground truth."""
    diff = pred - target
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    return {"mse": mse, "mae": mae}


def _normalize_split_name(name: str) -> str:
    """Normalize user-specified split names so we always work with train/valid/test."""
    lookup = {"train": "train", "valid": "valid", "validation": "valid", "val": "valid", "test": "test"}
    key = name.lower()
    if key not in lookup:
        raise ValueError(f"Unknown split '{name}'. Use one of: train/valid/test.")
    return lookup[key]


def _builder_signature_tokens(args: argparse.Namespace) -> List[str]:
    """Return the shared list of builder hyper-parameter tokens embedded in signatures."""
    return [
        f"seq{args.seq_len}",
        f"pred{args.pred_len}",
        f"c{args.enc_in}",
        f"topk{args.topk}",
        f"stride{args.kb_stride}",
    ]


def _weighted_signature_parts(args: argparse.Namespace, variant: EmbeddingVariant) -> List[str]:
    dataset_id = _sanitize_signature_field(args.data_path)
    metric = str(variant.config.get("metric", variant.signature_suffix or "acf")).lower()
    return [dataset_id, "weighted", metric, *_builder_signature_tokens(args)]


def _default_signature_parts(args: argparse.Namespace, variant: EmbeddingVariant) -> List[str]:
    tail_len: Optional[int] = variant.config.get("keep_steps") if variant.name == "tail_focus" else None
    raw_parts: List[Optional[str]] = [
        _sanitize_signature_field(args.data_path),
        variant.name,
        tail_len,
        *_builder_signature_tokens(args),
    ]
    return [str(part) for part in raw_parts if part not in (None, "")]


def _evaluate_variant(
    args: argparse.Namespace,
    variant: EmbeddingVariant,
    datasets: Tuple[Any, Any, Any],
) -> EvaluationRecord:
    """Run the retrieval builder for a single embedding variant and collect its metrics."""
    signature = _build_signature(args, variant)

    if variant.config is None:
        raise ValueError(f"Variant '{variant.name}' must supply a model configuration.")
    
    embedding_model = build_embedding_model(variant.config, seq_len=args.seq_len)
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
        "retrieval_backend": "faiss_v4",
        "cache_payload": "analysis",
        "retrieval_backend_params": {
            "index": "flat",
            "strict_history_only": False,
            "strict_timestamp_filter": True,
        },
    }

    builder = CausalRetrievalBuilder(rb_config, embedding_model)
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
    """Render a human-friendly table summarizing metrics across splits."""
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
    """Dump evaluation records into JSON for downstream analysis or reporting."""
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
    """Coordinate the end-to-end evaluation flow driven by the YAML config."""
    args = _parse_cli_args()
    args = _load_yaml_config(Path(args.config))
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    data_args = _make_data_namespace(args)
    datasets = _load_datasets(data_args)
    variants = _build_embedding_variants(args)
    if not variants:
        raise SystemExit("No embedding variants selected. Check evaluation.models in your config.")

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
