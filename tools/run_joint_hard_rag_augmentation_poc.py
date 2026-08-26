#!/usr/bin/env python3
"""Full-data POC for model-x-data hard regions and targeted RAG augmentation.

No samples are removed. A label-free joint representation combines history
properties with baseline/retrieval model behavior. Development labels select
hard, retrieval-addressable regions; a later validation block confirms them.
Only when that region gate passes do we train ordinary TSMixer forecasters with
full real-data exposure plus controlled replay or synthetic auxiliary samples.
The test split is never constructed or read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_tail_synthesis_optimization import _data_args, _predict, _train_model
from tools.tail_synthesis_utils import (
    build_tail_detector_features,
    causal_topk_neighbors,
    collect_windows,
    sample_errors,
    synthesize_aligned_neighbor_mix,
    synthesize_retrieved_transition_graft,
)


EPS = 1.0e-8
GROUPS = ("Base", "Hard-Replay", "Generic-RAG-Aug", "Targeted-RAG-Aug")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the joint hard-region RAG augmentation POC")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("analyze", "all"), default="all")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(dict(payload)), ensure_ascii=False, indent=2) + "\n")


def _load_config(path: Path) -> tuple[Dict[str, Any], str]:
    raw = path.expanduser().resolve().read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _channel_names(config: Mapping[str, Any]) -> tuple[str, ...]:
    dataset_path = _project_path(str(Path(config["data"]["root_path"]) / config["data"]["data_path"]))
    with dataset_path.open(newline="") as handle:
        header = next(csv.reader(handle))
    names = tuple(header[1:])
    channel_limit = int(config["data"].get("channel_limit", -1))
    return names if channel_limit <= 0 else names[:channel_limit]


def _display_feature_name(name: str, channels: tuple[str, ...]) -> str:
    family, separator, suffix = name.rpartition(".ch")
    if not separator or not suffix.isdigit():
        return name
    channel = int(suffix)
    return f"{family}.{channels[channel]}" if channel < len(channels) else name


def load_aligned_predictions(
    result_dir: Path,
    split: str,
    expected_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Restore predictions saved in shuffled evaluation order to dataset order."""

    indices = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    prediction = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False).astype(np.float32)
    true = np.load(result_dir / f"{split}_true.npy", allow_pickle=False).astype(np.float32)
    if indices.shape != (expected_count,) or prediction.shape[0] != expected_count or true.shape != prediction.shape:
        raise ValueError(f"Misaligned {split} artifacts in {result_dir}")
    if not np.array_equal(np.sort(indices), np.arange(expected_count, dtype=np.int64)):
        raise ValueError(f"{split} indices must be a permutation of dataset rows")
    aligned_prediction = np.empty_like(prediction)
    aligned_true = np.empty_like(true)
    aligned_prediction[indices] = prediction
    aligned_true[indices] = true
    return aligned_prediction, aligned_true


def temporal_masks(count: int, development_fraction: float, gap: int) -> Dict[str, np.ndarray]:
    split = int(round(count * float(development_fraction)))
    left = int(gap) // 2
    right = int(gap) - left
    development = np.zeros(count, dtype=bool)
    confirmation = np.zeros(count, dtype=bool)
    development[: split - left] = True
    confirmation[split + right :] = True
    if np.count_nonzero(development) < 100 or np.count_nonzero(confirmation) < 100:
        raise ValueError("Temporal development/confirmation blocks are too small")
    return {"development": development, "confirmation": confirmation}


def model_behavior_features(
    histories: np.ndarray,
    baseline_prediction: np.ndarray,
    retrieval_prediction: np.ndarray,
    scale_floor: np.ndarray | None = None,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build label-free model behavior features in history-relative units."""

    if baseline_prediction.shape != retrieval_prediction.shape:
        raise ValueError("Baseline and retrieval predictions must align")
    if histories.shape[0] != baseline_prediction.shape[0] or histories.shape[2] != baseline_prediction.shape[2]:
        raise ValueError("Histories and predictions must align")
    history_mean = histories.mean(axis=1, keepdims=True)
    if scale_floor is None:
        floor = np.full((1, 1, histories.shape[2]), 1.0e-6, dtype=np.float32)
    else:
        values = np.asarray(scale_floor, dtype=np.float32).reshape(1, 1, -1)
        if values.shape[2] != histories.shape[2] or np.any(values <= 0.0):
            raise ValueError("scale_floor must contain one positive value per channel")
        floor = values
    history_std = np.maximum(histories.std(axis=1, keepdims=True), floor)
    normalized_baseline = (baseline_prediction - history_mean) / history_std
    normalized_correction = (retrieval_prediction - baseline_prediction) / history_std
    features = np.concatenate(
        [
            normalized_baseline.reshape(histories.shape[0], -1),
            normalized_correction.reshape(histories.shape[0], -1),
        ],
        axis=1,
    ).astype(np.float32)
    diagnostics = {
        "baseline_forecast_magnitude": np.mean(np.abs(normalized_baseline), axis=(1, 2)).astype(np.float32),
        "baseline_forecast_variation": np.mean(np.std(normalized_baseline, axis=1), axis=1).astype(np.float32),
        "rag_correction_magnitude": np.mean(np.abs(normalized_correction), axis=(1, 2)).astype(np.float32),
        "rag_correction_variation": np.mean(np.std(normalized_correction, axis=1), axis=1).astype(np.float32),
    }
    return features, diagnostics


def _fit_pca_block(
    train_values: np.ndarray,
    validation_values: np.ndarray,
    dimensions: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, Dict[str, float | int]]:
    scaler = StandardScaler().fit(train_values)
    train_scaled = scaler.transform(train_values)
    validation_scaled = scaler.transform(validation_values)
    count = min(int(dimensions), train_scaled.shape[0], train_scaled.shape[1])
    pca = PCA(n_components=count, random_state=int(seed)).fit(train_scaled)
    train_pca = pca.transform(train_scaled)
    validation_pca = pca.transform(validation_scaled)
    output_scaler = StandardScaler().fit(train_pca)
    return (
        output_scaler.transform(train_pca).astype(np.float32) / np.sqrt(count),
        output_scaler.transform(validation_pca).astype(np.float32) / np.sqrt(count),
        {"dimensions": int(count), "explained_variance": float(np.sum(pca.explained_variance_ratio_))},
    )


def build_joint_space(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    train_baseline: np.ndarray,
    train_retrieval: np.ndarray,
    validation_baseline: np.ndarray,
    validation_retrieval: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], tuple[str, ...], np.ndarray, Dict[str, np.ndarray]]:
    """Fit data/model blocks on train only and return joint coordinates."""

    space = config["joint_space"]
    seed = int(config["experiment"]["seed"])
    train_data_features, feature_names = build_tail_detector_features(
        train_x, int(config["window"]["pred_len"])
    )
    validation_data_features, _ = build_tail_detector_features(
        validation_x, int(config["window"]["pred_len"])
    )
    scale_floor = np.quantile(
        train_x.std(axis=1),
        float(space["history_scale_floor_quantile"]),
        axis=0,
    ).astype(np.float32)
    train_model_features, train_model_diagnostics = model_behavior_features(
        train_x, train_baseline, train_retrieval, scale_floor
    )
    validation_model_features, validation_model_diagnostics = model_behavior_features(
        validation_x, validation_baseline, validation_retrieval, scale_floor
    )
    train_data, validation_data, data_meta = _fit_pca_block(
        train_data_features,
        validation_data_features,
        int(space["data_pca_dimensions"]),
        seed,
    )
    train_model, validation_model, model_meta = _fit_pca_block(
        train_model_features,
        validation_model_features,
        int(space["model_pca_dimensions"]),
        seed,
    )
    train_joint = np.concatenate([train_data, train_model], axis=1).astype(np.float32)
    validation_joint = np.concatenate([validation_data, validation_model], axis=1).astype(np.float32)
    view = PCA(n_components=2, random_state=seed).fit(train_joint)
    train_view = view.transform(train_joint).astype(np.float32)
    validation_view = view.transform(validation_joint).astype(np.float32)
    metadata = {
        "definition": "equal-weight history-property PCA plus label-free model-behavior PCA",
        "fit_split": "train only",
        "data_block": data_meta,
        "model_block": model_meta,
        "history_scale_floor": scale_floor,
        "joint_dimensions": int(train_joint.shape[1]),
        "view_explained_variance": float(np.sum(view.explained_variance_ratio_)),
    }
    return (
        train_joint,
        validation_joint,
        train_view,
        validation_view,
        metadata,
        feature_names,
        train_data_features,
        {"train": train_model_diagnostics, "validation": validation_model_diagnostics},
    )


def top_mask(values: np.ndarray, mask: np.ndarray, percent: float) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(mask, dtype=bool) & np.isfinite(values))
    output = np.zeros(values.shape[0], dtype=bool)
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    output[rows[np.argsort(values[rows])[-count:]]] = True
    return output


def filter_neighbors_to_same_cluster(
    neighbor_rows: np.ndarray,
    cluster_labels: np.ndarray,
) -> np.ndarray:
    """Keep causal candidates in the query's frozen joint-space region."""

    neighbors = np.asarray(neighbor_rows, dtype=np.int64)
    clusters = np.asarray(cluster_labels, dtype=np.int64).reshape(-1)
    if neighbors.ndim != 2 or neighbors.shape[0] != clusters.size:
        raise ValueError("Neighbor rows and cluster labels must align")
    output = np.full_like(neighbors, -1)
    for row in range(neighbors.shape[0]):
        candidates = neighbors[row]
        candidates = candidates[(candidates >= 0) & (candidates < clusters.size)]
        candidates = candidates[clusters[candidates] == clusters[row]]
        output[row, : candidates.size] = candidates
    return output


def synthesis_diagnostics(
    train_x: np.ndarray,
    train_y: np.ndarray,
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
    lineage: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    """Summarize novelty and coarse distribution validity without fitting a model."""

    def distribution(values: np.ndarray) -> Dict[str, float]:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        return {
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "p05": float(np.quantile(array, 0.05)),
            "p95": float(np.quantile(array, 0.95)),
        }

    train_full = np.concatenate([train_x, train_y], axis=1)
    synthetic_full = np.concatenate([synthetic_x, synthetic_y], axis=1)
    lower = np.quantile(train_full, 0.001, axis=(0, 1))
    upper = np.quantile(train_full, 0.999, axis=(0, 1))
    outside = (synthetic_full < lower[None, None, :]) | (synthetic_full > upper[None, None, :])
    summary: Dict[str, Any] = {
        "samples": int(synthetic_x.shape[0]),
        "unique_donor_fraction": float(
            np.unique(np.asarray(lineage["chosen_neighbor_rows"], dtype=np.int64)).size
            / synthetic_x.shape[0]
        ),
        "outside_train_0.1_to_99.9pct_fraction": float(np.mean(outside)),
    }
    for key in (
        "transition_distance_from_seed",
        "normalized_history_rms_from_seed",
        "normalized_future_rms_from_seed",
        "splice_step_ratio",
        "scale_ratio",
        "chosen_donor_prior_usage",
    ):
        if key in lineage:
            summary[key] = distribution(np.asarray(lineage[key]))
    return summary


def neighbor_label_affinity(
    reference_embedding: np.ndarray,
    query_embedding: np.ndarray,
    reference_target: np.ndarray,
    neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return target-label fraction and nearest distance in a train-fitted space."""

    reference = np.asarray(reference_embedding, dtype=np.float32)
    query = np.asarray(query_embedding, dtype=np.float32)
    target = np.asarray(reference_target, dtype=bool).reshape(-1)
    if reference.ndim != 2 or query.ndim != 2 or reference.shape[1] != query.shape[1]:
        raise ValueError("Reference and query embeddings must be aligned matrices")
    if reference.shape[0] != target.size:
        raise ValueError("Reference labels must align with the embedding")
    count = min(max(1, int(neighbors)), reference.shape[0])
    distances, indices = NearestNeighbors(n_neighbors=count).fit(reference).kneighbors(query)
    return target[indices].mean(axis=1).astype(np.float32), distances[:, 0].astype(np.float32)


def history_region_affinity(
    train_features: np.ndarray,
    synthetic_histories: np.ndarray,
    train_clusters: np.ndarray,
    selected_clusters: np.ndarray,
    pred_len: int,
    dimensions: int,
    neighbors: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure whether synthetic histories remain near the frozen data region."""

    synthetic_features, _ = build_tail_detector_features(synthetic_histories, int(pred_len))
    scaler = StandardScaler().fit(train_features)
    train_scaled = scaler.transform(train_features)
    synthetic_scaled = scaler.transform(synthetic_features)
    count = min(int(dimensions), train_scaled.shape[0], train_scaled.shape[1])
    projector = PCA(n_components=count, random_state=int(seed)).fit(train_scaled)
    train_embedding = projector.transform(train_scaled).astype(np.float32)
    synthetic_embedding = projector.transform(synthetic_scaled).astype(np.float32)
    return neighbor_label_affinity(
        train_embedding,
        synthetic_embedding,
        np.isin(train_clusters, selected_clusters),
        int(neighbors),
    )


def synthesize_from_config(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    neighbor_rows: np.ndarray,
    synthesis_config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Dispatch between the archived interpolation and transition-graft generators."""

    generator = str(synthesis_config.get("generator", "aligned_mix"))
    if generator == "aligned_mix":
        return synthesize_aligned_neighbor_mix(
            train_x,
            train_y,
            seed_rows,
            neighbor_rows,
            alpha=float(synthesis_config["alpha"]),
            selection=str(synthesis_config["neighbor_selection"]),
            target_mode=str(synthesis_config["target_mode"]),
        )
    if generator == "transition_graft":
        transition = synthesis_config["transition_graft"]
        return synthesize_retrieved_transition_graft(
            train_x,
            train_y,
            seed_rows,
            neighbor_rows,
            splice_fraction=float(transition["splice_fraction"]),
            blend_steps=int(transition["blend_steps"]),
            selection=str(synthesis_config["neighbor_selection"]),
            scale_ratio_min=float(transition["scale_ratio_min"]),
            scale_ratio_max=float(transition["scale_ratio_max"]),
            history_scale_floor_quantile=float(
                transition.get("history_scale_floor_quantile", 0.0)
            ),
        )
    raise ValueError(f"Unknown synthesis generator: {generator}")


def select_addressable_clusters(
    clusters: np.ndarray,
    development_mask: np.ndarray,
    baseline_error: np.ndarray,
    rag_gain: np.ndarray,
    cluster_count: int,
    min_cluster_count: int,
    target_fraction: float,
    hard_percent: float,
    min_rag_gain_enrichment: float = 0.0,
) -> tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    """Select supported development regions that are both hard and RAG-useful."""

    development = np.asarray(development_mask, dtype=bool)
    hard = top_mask(baseline_error, development, hard_percent)
    overall_error = float(np.mean(baseline_error[development]))
    overall_gain_fraction = float(np.mean(rag_gain[development]) / max(overall_error, EPS))
    overall_hard_rate = float(np.mean(hard[development]))
    stats: Dict[str, Any] = {}
    candidates = []
    for cluster in range(int(cluster_count)):
        mask = development & (clusters == cluster)
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        error_lift = float(np.mean(baseline_error[mask]) / overall_error)
        gain_fraction = float(np.mean(rag_gain[mask]) / max(np.mean(baseline_error[mask]), EPS))
        gain_enrichment = float(gain_fraction / max(overall_gain_fraction, EPS))
        hard_rate = float(np.mean(hard[mask]))
        hard_enrichment = hard_rate / max(overall_hard_rate, EPS)
        score = 0.0
        eligible = bool(
            count >= int(min_cluster_count)
            and error_lift >= 1.0
            and gain_fraction > 0.0
            and gain_enrichment >= float(min_rag_gain_enrichment)
        )
        if eligible:
            score = (
                max(error_lift - 1.0, 0.0)
                * gain_fraction
                * max(hard_enrichment, EPS)
                * np.sqrt(count)
            )
            candidates.append((score, cluster, count))
        stats[str(cluster)] = {
            "development_count": count,
            "baseline_error_lift": error_lift,
            "rag_improvement_pct": 100.0 * gain_fraction,
            "rag_gain_enrichment": gain_enrichment,
            "hard_rate": hard_rate,
            "hard_enrichment": hard_enrichment,
            "rag_beneficial_rate": float(np.mean(rag_gain[mask] > 0.0)),
            "hard_and_beneficial_rate": float(np.mean(hard[mask] & (rag_gain[mask] > 0.0))),
            "eligible": eligible,
            "selection_score": float(score),
        }
    candidates.sort(reverse=True)
    required = int(np.ceil(np.count_nonzero(development) * float(target_fraction)))
    selected = []
    selected_count = 0
    for _, cluster, count in candidates:
        selected.append(int(cluster))
        selected_count += int(count)
        if selected_count >= required:
            break
    if not selected:
        raise RuntimeError("No supported hard and RAG-addressable joint-space region was found")
    return np.asarray(selected, dtype=np.int64), stats, hard


def region_metrics(
    selected_mask: np.ndarray,
    segment_mask: np.ndarray,
    baseline_error: np.ndarray,
    rag_error: np.ndarray,
    hard_percent: float,
) -> Dict[str, float | int]:
    segment = np.asarray(segment_mask, dtype=bool)
    selected = segment & np.asarray(selected_mask, dtype=bool)
    hard = top_mask(baseline_error, segment, hard_percent)
    gain = baseline_error - rag_error
    overall_hard_rate = float(np.mean(hard[segment]))
    overall_improvement = float(100.0 * np.mean(gain[segment]) / np.mean(baseline_error[segment]))
    return {
        "samples": int(np.count_nonzero(selected)),
        "sample_fraction": float(np.mean(selected[segment])),
        "baseline_mae": float(np.mean(baseline_error[selected])),
        "baseline_error_lift": float(np.mean(baseline_error[selected]) / np.mean(baseline_error[segment])),
        "rag_mae": float(np.mean(rag_error[selected])),
        "rag_improvement_pct": float(100.0 * np.mean(gain[selected]) / np.mean(baseline_error[selected])),
        "overall_rag_improvement_pct": overall_improvement,
        "rag_gain_enrichment": float(
            (np.mean(gain[selected]) / np.mean(baseline_error[selected]))
            / max(np.mean(gain[segment]) / np.mean(baseline_error[segment]), EPS)
        ),
        "hard_rate": float(np.mean(hard[selected])),
        "hard_enrichment": float(np.mean(hard[selected]) / max(overall_hard_rate, EPS)),
        "rag_beneficial_rate": float(np.mean(gain[selected] > 0.0)),
        "hard_and_beneficial_rate": float(np.mean(hard[selected] & (gain[selected] > 0.0))),
    }


def _relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / control)


def forecast_metrics(
    prediction: np.ndarray,
    true: np.ndarray,
    masks: Mapping[str, np.ndarray],
    selected_region: np.ndarray,
) -> tuple[Dict[str, Any], np.ndarray]:
    errors = sample_errors(prediction, true)
    metrics: Dict[str, Any] = {}
    for segment, mask in masks.items():
        target = np.asarray(mask, dtype=bool) & selected_region
        head = np.asarray(mask, dtype=bool) & ~selected_region
        metrics[segment] = {
            "overall_mae": float(np.mean(errors["mae"][mask])),
            "overall_mse": float(np.mean(errors["mse"][mask])),
            "target_mae": float(np.mean(errors["mae"][target])),
            "target_mse": float(np.mean(errors["mse"][target])),
            "head_mae": float(np.mean(errors["mae"][head])),
            "overall_count": int(np.count_nonzero(mask)),
            "target_count": int(np.count_nonzero(target)),
        }
    return metrics, errors["mae"]


def _run_group(
    group: str,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    masks: Mapping[str, np.ndarray],
    selected_region: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
    auxiliary: tuple[np.ndarray, np.ndarray] | None,
    force: bool,
) -> Dict[str, Any]:
    run_dir = output_dir / "runs" / group / str(seed)
    result_path = run_dir / "results.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {group} seed={seed}", flush=True)
    auxiliary_x, auxiliary_y = auxiliary if auxiliary is not None else (None, None)
    model, training = _train_model(
        train_x,
        train_y,
        config,
        int(seed),
        auxiliary_x,
        auxiliary_y,
    )
    prediction = _predict(model, validation_x, int(config["training"]["eval_batch_size"]))
    metrics, errors = forecast_metrics(prediction, validation_y, masks, selected_region)
    torch.save(model.state_dict(), run_dir / "checkpoint.pth")
    np.savez_compressed(run_dir / "predictions.npz", validation=prediction, validation_sample_mae=errors)
    result = {
        "group": group,
        "seed": int(seed),
        "test_accessed": False,
        "training": training,
        "metrics": metrics,
    }
    _write_json(result_path, result)
    return result


def _moving_block_bootstrap(
    control: np.ndarray,
    method: np.ndarray,
    mask: np.ndarray,
    block_length: int,
    replicates: int,
    seed: int,
) -> Dict[str, float]:
    control_values = np.asarray(control, dtype=np.float64)[mask]
    method_values = np.asarray(method, dtype=np.float64)[mask]
    count = control_values.size
    block = min(int(block_length), count)
    starts = np.arange(count - block + 1)
    blocks_needed = int(np.ceil(count / block))
    rng = np.random.default_rng(int(seed))
    gains = []
    for _ in range(int(replicates)):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        rows = np.concatenate([np.arange(start, start + block) for start in chosen])[:count]
        gains.append(_relative_improvement(float(np.mean(control_values[rows])), float(np.mean(method_values[rows]))))
    return {
        "mean_pct": _relative_improvement(float(np.mean(control_values)), float(np.mean(method_values))),
        "ci95_low_pct": float(np.quantile(gains, 0.025)),
        "ci95_high_pct": float(np.quantile(gains, 0.975)),
    }


def aggregate_training_results(
    run_results: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    confirmation_mask: np.ndarray,
    selected_region: np.ndarray,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    seeds = [str(value) for value in config["experiment"]["seeds"]]
    aggregate: Dict[str, Any] = {}
    mean_errors: Dict[str, np.ndarray] = {}
    for group in GROUPS:
        error_rows = [
            np.load(output_dir / "runs" / group / seed / "predictions.npz", allow_pickle=False)[
                "validation_sample_mae"
            ]
            for seed in seeds
        ]
        mean_errors[group] = np.mean(np.stack(error_rows, axis=0), axis=0)
        aggregate[group] = {}
        for metric in ("overall_mae", "target_mae", "head_mae"):
            values = np.asarray(
                [run_results[group][seed]["metrics"]["confirmation"][metric] for seed in seeds],
                dtype=np.float64,
            )
            aggregate[group][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "by_seed": {seed: float(value) for seed, value in zip(seeds, values)},
            }
    target_group = "Targeted-RAG-Aug"
    comparisons: Dict[str, Any] = {}
    target_mask = confirmation_mask & selected_region
    for control in ("Base", "Hard-Replay", "Generic-RAG-Aug"):
        comparisons[control] = {
            metric: _relative_improvement(
                aggregate[control][metric]["mean"], aggregate[target_group][metric]["mean"]
            )
            for metric in ("overall_mae", "target_mae", "head_mae")
        }
        comparisons[control]["target_block_bootstrap"] = _moving_block_bootstrap(
            mean_errors[control],
            mean_errors[target_group],
            target_mask,
            int(config["evaluation"]["bootstrap_block_length"]),
            int(config["evaluation"]["bootstrap_replicates"]),
            23000 + sum(ord(char) for char in control),
        )
    base_by_seed = aggregate["Base"]["target_mae"]["by_seed"]
    target_by_seed = aggregate[target_group]["target_mae"]["by_seed"]
    positive_seeds = sum(target_by_seed[seed] < base_by_seed[seed] for seed in seeds)
    gates = config["gates"]
    gate = {
        "target_improvement_vs_base_pct": comparisons["Base"]["target_mae"],
        "overall_improvement_vs_base_pct": comparisons["Base"]["overall_mae"],
        "target_improvement_vs_replay_pct": comparisons["Hard-Replay"]["target_mae"],
        "target_improvement_vs_generic_pct": comparisons["Generic-RAG-Aug"]["target_mae"],
        "head_degradation_vs_base_pct": -comparisons["Base"]["head_mae"],
        "positive_seeds_vs_base": int(positive_seeds),
    }
    gate["passed"] = bool(
        gate["target_improvement_vs_base_pct"]
        >= float(gates["augmentation_target_improvement_vs_base_min_pct"])
        and gate["overall_improvement_vs_base_pct"]
        >= float(gates["augmentation_overall_improvement_vs_base_min_pct"])
        and gate["target_improvement_vs_replay_pct"]
        >= float(gates["augmentation_target_improvement_vs_replay_min_pct"])
        and gate["target_improvement_vs_generic_pct"]
        >= float(gates["augmentation_target_improvement_vs_generic_min_pct"])
        and gate["positive_seeds_vs_base"]
        >= int(gates["augmentation_positive_seeds_vs_base_min"])
        and gate["head_degradation_vs_base_pct"]
        <= float(gates["augmentation_head_degradation_max_pct"])
    )
    return {"aggregate": aggregate, "comparisons": comparisons, "gate": gate}


def plot_joint_space(
    validation_view: np.ndarray,
    development_mask: np.ndarray,
    confirmation_mask: np.ndarray,
    selected_region: np.ndarray,
    baseline_error: np.ndarray,
    rag_gain: np.ndarray,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))
    for axis, values, title, cmap in (
        (axes[0], baseline_error, "Base-model error", "magma"),
        (axes[1], rag_gain, "RAG error reduction", "coolwarm"),
    ):
        shown = development_mask
        points = axis.scatter(
            validation_view[shown, 0],
            validation_view[shown, 1],
            c=values[shown],
            s=10,
            alpha=0.72,
            cmap=cmap,
        )
        chosen = shown & selected_region
        axis.scatter(
            validation_view[chosen, 0],
            validation_view[chosen, 1],
            facecolors="none",
            edgecolors="lime",
            s=25,
            linewidths=0.8,
        )
        axis.set_title(title + " (development)")
        figure.colorbar(points, ax=axis, fraction=0.046)
    axes[2].scatter(
        validation_view[confirmation_mask, 0],
        validation_view[confirmation_mask, 1],
        c="lightgray",
        s=9,
        alpha=0.55,
        label="other confirmation",
    )
    chosen = confirmation_mask & selected_region
    axes[2].scatter(
        validation_view[chosen, 0],
        validation_view[chosen, 1],
        c=baseline_error[chosen],
        cmap="magma",
        s=18,
        label="frozen target region",
    )
    axes[2].set_title("Frozen regions on confirmation")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("joint-space PC1")
        axis.set_ylabel("joint-space PC2")
    figure.tight_layout()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_dir / "joint_hard_rag_regions.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_training_results(training: Mapping[str, Any], output_dir: Path) -> None:
    if not training:
        return
    aggregate = training["aggregate"]
    positions = np.arange(len(GROUPS))
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for axis, metric, title in (
        (axes[0], "overall_mae", "Confirmation overall MAE"),
        (axes[1], "target_mae", "Confirmation target-region MAE"),
    ):
        means = [aggregate[group][metric]["mean"] for group in GROUPS]
        stds = [aggregate[group][metric]["std"] for group in GROUPS]
        axis.bar(positions, means, yerr=stds, capsize=3, color=("#4c78a8", "#72b7b2", "#b279a2", "#f2cf5b"))
        axis.set_xticks(positions, ("Base", "Replay", "Generic RAG", "Targeted RAG"), rotation=18)
        axis.set_ylabel("MAE (lower is better)")
        axis.set_title(title)
        padding = max(0.001, 0.18 * (max(means) - min(means)))
        axis.set_ylim(min(means) - padding, max(means) + padding)
    figure.tight_layout()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_dir / "targeted_rag_training_results.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_transition_examples(
    train_x: np.ndarray,
    train_y: np.ndarray,
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
    lineage: Mapping[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Visualize coherent seed-prefix/donor-transition grafts on the target channel."""

    if synthetic_x.shape[0] == 0 or "splice_index" not in lineage:
        return
    distance = np.asarray(lineage["normalized_future_rms_from_seed"], dtype=np.float32)
    positions = [int(np.argmin(np.abs(distance - np.quantile(distance, q)))) for q in (0.25, 0.5, 0.75)]
    figure, axes = plt.subplots(len(positions), 1, figsize=(11.0, 7.2), sharex=True)
    boundary = train_x.shape[1]
    for axis, position in zip(np.atleast_1d(axes), positions):
        seed_row = int(lineage["seed_rows"][position])
        seed = np.concatenate([train_x[seed_row, :, -1], train_y[seed_row, :, -1]])
        synthetic = np.concatenate([synthetic_x[position, :, -1], synthetic_y[position, :, -1]])
        axis.plot(seed, color="#9c9c9c", linewidth=1.2, label="real seed")
        axis.plot(synthetic, color="#e59f00", linewidth=1.5, label="RAG transition graft")
        axis.axvline(int(lineage["splice_index"][position]), color="#4c78a8", linestyle="--", linewidth=1.0)
        axis.axvline(boundary - 1, color="black", linestyle=":", linewidth=1.0)
        axis.set_title(f"normalized future distance={distance[position]:.2f}", fontsize=9)
        axis.set_ylabel("OT")
    axes[0].legend(fontsize=8, loc="best")
    axes[-1].set_xlabel("window step (dotted line: forecast boundary)")
    figure.suptitle("Retrieved state-transition graft examples", fontsize=12)
    figure.tight_layout()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_dir / "transition_graft_examples.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_property_shifts(properties: list[Mapping[str, Any]], output_dir: Path) -> None:
    labels = [str(item["feature"]) for item in properties][::-1]
    development = [float(item["development_standardized_mean_shift"]) for item in properties][::-1]
    confirmation = [float(item["confirmation_standardized_mean_shift"]) for item in properties][::-1]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(8.8, 4.8))
    axis.barh(positions - 0.18, development, 0.36, label="development")
    axis.barh(positions + 0.18, confirmation, 0.36, label="confirmation")
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_yticks(positions, labels)
    axis.set_xlabel("target-region mean shift (train-standardized units)")
    axis.set_title("History properties of the frozen target regions")
    axis.legend()
    figure.tight_layout()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_dir / "joint_region_properties.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_dir = _project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)

    args = _data_args(config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, _ = collect_windows(validation_data)
    baseline_dir = _project_path(config["source_artifacts"]["baseline_results"])
    retrieval_dir = _project_path(config["source_artifacts"]["retrieval_results"])
    train_baseline, train_true = load_aligned_predictions(baseline_dir, "train", train_x.shape[0])
    train_retrieval, retrieval_train_true = load_aligned_predictions(retrieval_dir, "train", train_x.shape[0])
    validation_baseline, validation_true = load_aligned_predictions(
        baseline_dir, "val", validation_x.shape[0]
    )
    validation_retrieval, retrieval_validation_true = load_aligned_predictions(
        retrieval_dir, "val", validation_x.shape[0]
    )
    for observed, expected, label in (
        (train_true, train_y, "baseline train"),
        (retrieval_train_true, train_y, "retrieval train"),
        (validation_true, validation_y, "baseline validation"),
        (retrieval_validation_true, validation_y, "retrieval validation"),
    ):
        if not np.allclose(observed, expected, atol=1.0e-6):
            raise ValueError(f"{label} targets do not match the current dataset")

    (
        train_joint,
        validation_joint,
        train_view,
        validation_view,
        joint_meta,
        feature_names,
        train_data_features,
        model_diagnostics,
    ) = build_joint_space(
        train_x,
        validation_x,
        train_baseline,
        train_retrieval,
        validation_baseline,
        validation_retrieval,
        config,
    )
    space_cfg = config["joint_space"]
    clusterer = KMeans(
        n_clusters=int(space_cfg["clusters"]),
        n_init=int(space_cfg["kmeans_n_init"]),
        random_state=int(config["experiment"]["seed"]),
    ).fit(train_joint)
    train_clusters = clusterer.labels_.astype(np.int64)
    validation_clusters = clusterer.predict(validation_joint).astype(np.int64)
    masks = temporal_masks(
        validation_x.shape[0],
        float(space_cfg["validation_development_fraction"]),
        int(space_cfg["temporal_gap_windows"]),
    )
    baseline_error = sample_errors(validation_baseline, validation_y)["mae"]
    rag_error = sample_errors(validation_retrieval, validation_y)["mae"]
    rag_gain = baseline_error - rag_error
    selected_clusters, cluster_stats, development_hard = select_addressable_clusters(
        validation_clusters,
        masks["development"],
        baseline_error,
        rag_gain,
        int(space_cfg["clusters"]),
        int(space_cfg["min_development_cluster_count"]),
        float(space_cfg["target_development_fraction"]),
        float(space_cfg["hard_percent"]),
        float(space_cfg.get("min_cluster_rag_gain_enrichment", 0.0)),
    )
    selected_region = np.isin(validation_clusters, selected_clusters)
    development_metrics = region_metrics(
        selected_region,
        masks["development"],
        baseline_error,
        rag_error,
        float(space_cfg["hard_percent"]),
    )
    confirmation_metrics = region_metrics(
        selected_region,
        masks["confirmation"],
        baseline_error,
        rag_error,
        float(space_cfg["hard_percent"]),
    )
    gates = config["gates"]
    region_gate = {
        "confirm_error_lift": confirmation_metrics["baseline_error_lift"],
        "confirm_hard_enrichment": confirmation_metrics["hard_enrichment"],
        "confirm_rag_improvement_pct": confirmation_metrics["rag_improvement_pct"],
        "confirm_rag_gain_enrichment": confirmation_metrics["rag_gain_enrichment"],
    }
    region_gate["passed"] = bool(
        region_gate["confirm_error_lift"] >= float(gates["region_confirm_error_lift_min"])
        and region_gate["confirm_hard_enrichment"]
        >= float(gates["region_confirm_hard_enrichment_min"])
        and region_gate["confirm_rag_improvement_pct"]
        >= float(gates["region_confirm_rag_improvement_min_pct"])
        and region_gate["confirm_rag_gain_enrichment"]
        >= float(gates["region_confirm_rag_gain_enrichment_min"])
    )

    joint_neighbors, _ = causal_topk_neighbors(
        train_joint,
        train_joint,
        train_starts,
        train_starts,
        window_span=int(config["window"]["seq_len"] + config["window"]["pred_len"]),
        topk=int(config["retrieval"]["topk"]),
        query_chunk_size=int(config["retrieval"]["query_chunk_size"]),
    )
    same_cluster_required = bool(config["retrieval"].get("require_same_joint_cluster", False))
    if same_cluster_required:
        joint_neighbors = filter_neighbors_to_same_cluster(joint_neighbors, train_clusters)
        valid_retrieval = np.any(joint_neighbors >= 0, axis=1)
    else:
        valid_retrieval = np.all(joint_neighbors >= 0, axis=1)
    target_seed_rows = np.flatnonzero(valid_retrieval & np.isin(train_clusters, selected_clusters))
    if target_seed_rows.size == 0:
        raise RuntimeError("The frozen target regions contain no causal train seeds")
    random_pool = np.flatnonzero(valid_retrieval)
    rng = np.random.default_rng(int(config["experiment"]["seed"]) + 701)
    generic_seed_rows = rng.choice(random_pool, size=target_seed_rows.size, replace=False)

    selected_development = masks["development"] & selected_region
    history_mean = np.mean(train_data_features, axis=0)
    history_std = np.clip(np.std(train_data_features, axis=0), 1.0e-6, None)
    validation_features, _ = build_tail_detector_features(validation_x, int(config["window"]["pred_len"]))
    development_effect = (
        np.mean((validation_features[selected_development] - history_mean) / history_std, axis=0)
        - np.mean((validation_features[masks["development"]] - history_mean) / history_std, axis=0)
    )
    selected_confirmation = masks["confirmation"] & selected_region
    confirmation_effect = (
        np.mean((validation_features[selected_confirmation] - history_mean) / history_std, axis=0)
        - np.mean((validation_features[masks["confirmation"]] - history_mean) / history_std, axis=0)
    )
    property_rows = np.argsort(np.abs(development_effect))[-8:][::-1]
    channels = _channel_names(config)
    history_properties = [
        {
            "feature": _display_feature_name(feature_names[row], channels),
            "development_standardized_mean_shift": float(development_effect[row]),
            "confirmation_standardized_mean_shift": float(confirmation_effect[row]),
            "sign_consistent": bool(development_effect[row] * confirmation_effect[row] > 0.0),
        }
        for row in property_rows
    ]
    model_properties = {}
    for name, values in model_diagnostics["validation"].items():
        development_overall = float(np.mean(values[masks["development"]]))
        development_target = float(np.mean(values[selected_development]))
        confirmation_overall = float(np.mean(values[masks["confirmation"]]))
        confirmation_target = float(np.mean(values[selected_confirmation]))
        model_properties[name] = {
            "development_overall": development_overall,
            "development_target": development_target,
            "development_target_overall_ratio": development_target / max(development_overall, EPS),
            "confirmation_overall": confirmation_overall,
            "confirmation_target": confirmation_target,
            "confirmation_target_overall_ratio": confirmation_target / max(confirmation_overall, EPS),
        }

    results: Dict[str, Any] = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "test_accessed": False,
        "protocol": {
            "artificial_samples_removed": 0,
            "real_train_windows": int(train_x.shape[0]),
            "validation_windows": int(validation_x.shape[0]),
            "development_windows": int(np.count_nonzero(masks["development"])),
            "embargo_windows": int(validation_x.shape[0] - sum(np.count_nonzero(mask) for mask in masks.values())),
            "confirmation_windows": int(np.count_nonzero(masks["confirmation"])),
            "source_prediction_model": "TSMixer baseline versus RetrievalAugmentedForecaster(TSMixer)",
        },
        "joint_space": joint_meta,
        "region_discovery": {
            "selection_split": "validation development",
            "confirmation_split": "later validation after 120-window embargo",
            "selected_clusters": selected_clusters,
            "cluster_statistics": cluster_stats,
            "development": development_metrics,
            "confirmation": confirmation_metrics,
            "gate": region_gate,
            "history_property_shifts": history_properties,
            "model_behavior_properties": model_properties,
        },
        "augmentation": {
            "full_real_data_preserved_every_update": True,
            "target_train_seeds": int(target_seed_rows.size),
            "generic_train_seeds": int(generic_seed_rows.size),
            "causal_joint_space_neighbor_topk": int(config["retrieval"]["topk"]),
            "same_joint_cluster_required": same_cluster_required,
            "generator": str(config["synthesis"].get("generator", "aligned_mix")),
            "alpha": (
                float(config["synthesis"]["alpha"])
                if "alpha" in config["synthesis"]
                else None
            ),
            "target_mode": config["synthesis"].get("target_mode"),
            "neighbor_selection": str(config["synthesis"]["neighbor_selection"]),
            "transition_graft": config["synthesis"].get("transition_graft"),
            "auxiliary_loss_weight": float(config["synthesis"]["auxiliary_loss_weight"]),
        },
    }
    np.savez_compressed(
        output_dir / "joint_space.npz",
        train_view=train_view,
        validation_view=validation_view,
        train_clusters=train_clusters,
        validation_clusters=validation_clusters,
        development_mask=masks["development"],
        confirmation_mask=masks["confirmation"],
        development_hard_mask=development_hard,
        selected_clusters=selected_clusters,
        selected_region=selected_region,
        baseline_error=baseline_error,
        rag_error=rag_error,
        rag_gain=rag_gain,
        target_seed_rows=target_seed_rows,
        generic_seed_rows=generic_seed_rows,
        joint_neighbors=joint_neighbors,
    )
    plot_joint_space(
        validation_view,
        masks["development"],
        masks["confirmation"],
        selected_region,
        baseline_error,
        rag_gain,
        output_dir,
    )
    plot_property_shifts(history_properties, output_dir)
    _write_json(output_dir / "summary.json", results)
    print(json.dumps(_json_ready(results["region_discovery"]), ensure_ascii=False, indent=2), flush=True)

    if cli.stage == "all" and region_gate["passed"]:
        target_synth_x, target_synth_y, target_lineage = synthesize_from_config(
            train_x,
            train_y,
            target_seed_rows,
            joint_neighbors,
            config["synthesis"],
        )
        generic_synth_x, generic_synth_y, generic_lineage = synthesize_from_config(
            train_x,
            train_y,
            generic_seed_rows,
            joint_neighbors,
            config["synthesis"],
        )
        affinity_neighbors = int(config["synthesis"].get("history_affinity_neighbors", 5))
        target_affinity, target_affinity_distance = history_region_affinity(
            train_data_features,
            target_synth_x,
            train_clusters,
            selected_clusters,
            int(config["window"]["pred_len"]),
            int(config["joint_space"]["data_pca_dimensions"]),
            affinity_neighbors,
            int(config["experiment"]["seed"]),
        )
        generic_affinity, generic_affinity_distance = history_region_affinity(
            train_data_features,
            generic_synth_x,
            train_clusters,
            selected_clusters,
            int(config["window"]["pred_len"]),
            int(config["joint_space"]["data_pca_dimensions"]),
            affinity_neighbors,
            int(config["experiment"]["seed"]),
        )
        affinity_minimum = config["synthesis"].get("target_history_affinity_min")
        candidate_count = int(target_seed_rows.size)
        if affinity_minimum is not None:
            keep = target_affinity >= float(affinity_minimum)
            retained_count = int(np.count_nonzero(keep))
            if retained_count < 100:
                raise RuntimeError(
                    f"History-region filter retained only {retained_count} target samples"
                )
            target_synth_x = target_synth_x[keep]
            target_synth_y = target_synth_y[keep]
            target_seed_rows = target_seed_rows[keep]
            target_lineage = {key: value[keep] for key, value in target_lineage.items()}
            generic_keep = np.sort(
                rng.choice(generic_seed_rows.size, size=retained_count, replace=False)
            )
            generic_synth_x = generic_synth_x[generic_keep]
            generic_synth_y = generic_synth_y[generic_keep]
            generic_seed_rows = generic_seed_rows[generic_keep]
            generic_lineage = {
                key: value[generic_keep] for key, value in generic_lineage.items()
            }
        results["augmentation"].update(
            {
                "target_candidate_seeds": candidate_count,
                "target_train_seeds": int(target_seed_rows.size),
                "generic_train_seeds": int(generic_seed_rows.size),
                "history_affinity_neighbors": affinity_neighbors,
                "target_history_affinity_min": affinity_minimum,
                "target_candidate_history_affinity_mean": float(np.mean(target_affinity)),
                "target_candidate_history_affinity_median": float(np.median(target_affinity)),
                "target_candidate_history_affinity_pass_fraction": (
                    float(np.mean(target_affinity >= float(affinity_minimum)))
                    if affinity_minimum is not None
                    else 1.0
                ),
                "target_candidate_nearest_history_distance_median": float(
                    np.median(target_affinity_distance)
                ),
                "generic_candidate_history_affinity_mean": float(np.mean(generic_affinity)),
                "generic_candidate_nearest_history_distance_median": float(
                    np.median(generic_affinity_distance)
                ),
            }
        )
        target_synthesis_diagnostics = synthesis_diagnostics(
            train_x, train_y, target_synth_x, target_synth_y, target_lineage
        )
        generic_synthesis_diagnostics = synthesis_diagnostics(
            train_x, train_y, generic_synth_x, generic_synth_y, generic_lineage
        )
        results["augmentation"]["target_synthesis_diagnostics"] = target_synthesis_diagnostics
        results["augmentation"]["generic_synthesis_diagnostics"] = generic_synthesis_diagnostics
        np.savez_compressed(
            output_dir / "synthetic.npz",
            target_histories=target_synth_x,
            target_futures=target_synth_y,
            generic_histories=generic_synth_x,
            generic_futures=generic_synth_y,
            target_seed_rows=target_seed_rows,
            generic_seed_rows=generic_seed_rows,
            target_neighbor_rows=target_lineage["chosen_neighbor_rows"],
            generic_neighbor_rows=generic_lineage["chosen_neighbor_rows"],
            **{f"target_lineage_{key}": value for key, value in target_lineage.items()},
            **{f"generic_lineage_{key}": value for key, value in generic_lineage.items()},
        )
        if str(config["synthesis"].get("generator", "aligned_mix")) == "transition_graft":
            plot_transition_examples(
                train_x,
                train_y,
                target_synth_x,
                target_synth_y,
                target_lineage,
                output_dir,
            )
        _write_json(output_dir / "summary.json", results)
        auxiliaries = {
            "Base": None,
            "Hard-Replay": (train_x[target_seed_rows], train_y[target_seed_rows]),
            "Generic-RAG-Aug": (generic_synth_x, generic_synth_y),
            "Targeted-RAG-Aug": (target_synth_x, target_synth_y),
        }
        run_results: Dict[str, Dict[str, Any]] = {group: {} for group in GROUPS}
        for group in GROUPS:
            for seed in [int(value) for value in config["experiment"]["seeds"]]:
                run_results[group][str(seed)] = _run_group(
                    group,
                    seed,
                    train_x,
                    train_y,
                    validation_x,
                    validation_y,
                    masks,
                    selected_region,
                    config,
                    output_dir,
                    auxiliaries[group],
                    cli.force,
                )
        training_summary = aggregate_training_results(
            run_results,
            output_dir,
            masks["confirmation"],
            selected_region,
            config,
        )
        results["training_results"] = training_summary
        results["decision"] = {
            "region_gate_passed": True,
            "augmentation_gate_passed": bool(training_summary["gate"]["passed"]),
        }
        plot_training_results(training_summary, output_dir)
    else:
        results["decision"] = {
            "region_gate_passed": bool(region_gate["passed"]),
            "augmentation_gate_passed": False,
            "training_skipped": cli.stage != "all" or not region_gate["passed"],
        }
    _write_json(output_dir / "summary.json", results)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
