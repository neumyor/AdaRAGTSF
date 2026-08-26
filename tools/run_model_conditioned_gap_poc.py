#!/usr/bin/env python3
"""Run the minimal model-conditioned data-gap proof of concept.

The detector uses only histories, training-set coverage and prediction changes
from one training run of the target forecaster. Validation futures are read
only after scoring, to measure the causal damage of the controlled holes.
The original test split is never constructed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import Normalize
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from models import PatchTST, TSMixer
from tools.tail_synthesis_utils import (
    build_tail_detector_features,
    causal_topk_neighbors,
    collect_windows,
    sample_errors,
)


GROUPS = ("Full", "Gap", "Replay", "RAG-Fill")
MODEL_NAMES = ("TSMixer", "PatchTST")
EPS = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model-conditioned data-gap proof of concept")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("all", "prepare", "run", "plot"), default="all")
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
    resolved = path.expanduser().resolve()
    raw = resolved.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {resolved}")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _data_args(config: Mapping[str, Any]) -> SimpleNamespace:
    values = {**config["data"], **config["window"]}
    values["batch_size"] = int(config["training"]["batch_size"])
    values["num_workers"] = 0
    values["augmentation_ratio"] = 0.0
    return SimpleNamespace(**values)


def _model_args(model_name: str, config: Mapping[str, Any], channels: int) -> SimpleNamespace:
    params = dict(config["models"][model_name])
    base = {
        "task_name": "long_term_forecast",
        "seq_len": int(config["window"]["seq_len"]),
        "pred_len": int(config["window"]["pred_len"]),
        "enc_in": int(channels),
    }
    base.update(params)
    return SimpleNamespace(**base)


def _build_model(model_name: str, config: Mapping[str, Any], channels: int) -> torch.nn.Module:
    args = _model_args(model_name, config, channels)
    if model_name == "TSMixer":
        return TSMixer.Model(args).float()
    if model_name == "PatchTST":
        return PatchTST.Model(args).float()
    raise ValueError(f"Unsupported model: {model_name}")


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _predict(model: torch.nn.Module, histories: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, histories.shape[0], int(batch_size)):
            batch = torch.from_numpy(histories[start : start + int(batch_size)]).float()
            output = model(batch, None, None, None)
            predictions.append(output.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(predictions, axis=0)


def _cycle_rows(
    order: np.ndarray,
    cursor: int,
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    pieces = []
    remaining = int(size)
    while remaining > 0:
        take = min(remaining, order.size - cursor)
        pieces.append(order[cursor : cursor + take])
        cursor += take
        remaining -= take
        if cursor == order.size:
            order = rng.permutation(order.size)
            cursor = 0
    return np.concatenate(pieces), order, cursor


def _train(
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    capture_snapshots: bool,
    auxiliary_x: np.ndarray | None = None,
    auxiliary_y: np.ndarray | None = None,
) -> tuple[torch.nn.Module, np.ndarray, np.ndarray, Dict[str, Any]]:
    if (auxiliary_x is None) != (auxiliary_y is None):
        raise ValueError("Auxiliary histories and futures must be supplied together")
    _set_seed(seed)
    training = config["training"]
    model = _build_model(model_name, config, train_x.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
    updates = int(training["fixed_updates"])
    batch_size = int(training["batch_size"])
    eval_batch_size = int(training["eval_batch_size"])
    snapshot_steps = {
        max(1, min(updates, int(round(updates * float(fraction)))))
        for fraction in training["snapshot_fractions"]
    }

    real_rng = np.random.default_rng(int(seed) + 101)
    real_order = real_rng.permutation(train_x.shape[0])
    real_cursor = 0
    aux_rng = np.random.default_rng(int(seed) + 211)
    if auxiliary_x is not None:
        aux_order = aux_rng.permutation(auxiliary_x.shape[0])
        aux_cursor = 0
    else:
        aux_order = np.empty(0, dtype=np.int64)
        aux_cursor = 0

    snapshots = []
    real_losses = []
    auxiliary_losses = []
    started = perf_counter()
    for step in range(1, updates + 1):
        model.train()
        rows, real_order, real_cursor = _cycle_rows(real_order, real_cursor, batch_size, real_rng)
        batch_x = torch.from_numpy(train_x[rows]).float()
        batch_y = torch.from_numpy(train_y[rows]).float()
        optimizer.zero_grad(set_to_none=True)
        real_loss = torch.mean((model(batch_x, None, None, None) - batch_y) ** 2)
        loss = real_loss
        real_losses.append(float(real_loss.detach().cpu()))
        if auxiliary_x is not None:
            aux_rows, aux_order, aux_cursor = _cycle_rows(
                aux_order,
                aux_cursor,
                int(training["auxiliary_batch_size"]),
                aux_rng,
            )
            aux_x = torch.from_numpy(auxiliary_x[aux_rows]).float()
            aux_y = torch.from_numpy(auxiliary_y[aux_rows]).float()
            auxiliary_loss = torch.mean((model(aux_x, None, None, None) - aux_y) ** 2)
            auxiliary_losses.append(float(auxiliary_loss.detach().cpu()))
            loss = loss + float(training["auxiliary_loss_weight"]) * auxiliary_loss
        loss.backward()
        optimizer.step()
        if capture_snapshots and step in snapshot_steps:
            snapshots.append(_predict(model, validation_x, eval_batch_size))
        if step % 100 == 0:
            print(
                f"[{model_name}] update {step}/{updates}: real_mse={np.mean(real_losses[-100:]):.6f}",
                flush=True,
            )

    prediction = _predict(model, validation_x, eval_batch_size)
    if capture_snapshots and (not snapshots or len(snapshots) != len(snapshot_steps)):
        raise RuntimeError("Training snapshots were not captured at every configured step")
    snapshot_array = (
        np.stack(snapshots, axis=0).astype(np.float32)
        if snapshots
        else np.empty((0, *prediction.shape), dtype=np.float32)
    )
    metadata = {
        "updates": updates,
        "real_batch_size": batch_size,
        "real_draws": updates * batch_size,
        "auxiliary_batch_size": int(training["auxiliary_batch_size"]) if auxiliary_x is not None else 0,
        "auxiliary_draws": updates * int(training["auxiliary_batch_size"]) if auxiliary_x is not None else 0,
        "auxiliary_loss_weight": float(training["auxiliary_loss_weight"]) if auxiliary_x is not None else 0.0,
        "snapshot_steps": sorted(snapshot_steps) if capture_snapshots else [],
        "final_100_real_mse": float(np.mean(real_losses[-100:])),
        "final_100_auxiliary_mse": float(np.mean(auxiliary_losses[-100:])) if auxiliary_losses else None,
        "wall_seconds": float(perf_counter() - started),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    return model, prediction, snapshot_array, metadata


def rank01(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Return finite ranks in [0, 1], leaving invalid entries at zero."""

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    mask = np.isfinite(array) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(array)
    output = np.zeros(array.size, dtype=np.float32)
    if np.count_nonzero(mask) == 1:
        output[mask] = 1.0
    elif np.count_nonzero(mask) > 1:
        output[mask] = ((rankdata(array[mask], method="average") - 1.0) / (np.count_nonzero(mask) - 1.0)).astype(
            np.float32
        )
    return output


def choose_hole_clusters(
    train_coordinates: np.ndarray,
    train_clusters: np.ndarray,
    validation_clusters: np.ndarray,
    centers: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Choose four supported, target-visible clusters without reading labels."""

    atlas = config["atlas"]
    cluster_count = int(atlas["clusters"])
    train_counts = np.bincount(train_clusters, minlength=cluster_count)
    validation_counts = np.bincount(validation_clusters, minlength=cluster_count)
    candidates = np.flatnonzero(
        (train_counts >= int(atlas["min_train_cluster"]))
        & (validation_counts >= int(atlas["min_validation_cluster"]))
    )
    selected_count = int(atlas["selected_holes"])
    if candidates.size < selected_count:
        raise RuntimeError(
            f"Only {candidates.size} clusters satisfy support constraints; need {selected_count}"
        )

    total_limit = int(np.floor(train_coordinates.shape[0] * float(atlas["max_total_removed_fraction"])))
    removal_fraction = float(atlas["removal_fraction"])
    best_score = -np.inf
    best_combo: Sequence[int] | None = None
    center_scale = np.median(
        np.linalg.norm(centers[candidates][:, None, :] - centers[candidates][None, :, :], axis=2)
    )
    center_scale = max(float(center_scale), EPS)
    for combo in itertools.combinations(candidates.tolist(), selected_count):
        removed = sum(int(np.floor(train_counts[c] * removal_fraction)) for c in combo)
        if removed > total_limit:
            continue
        demand = sum(np.log1p(validation_counts[c]) for c in combo)
        pairs = list(itertools.combinations(combo, 2))
        diversity = np.mean([np.linalg.norm(centers[a] - centers[b]) for a, b in pairs]) / center_scale
        score = float(demand + 0.25 * diversity)
        if score > best_score:
            best_score = score
            best_combo = combo
    if best_combo is None:
        raise RuntimeError("No supported four-cluster combination fits the removal budget")
    return np.asarray(best_combo, dtype=np.int64)


def controlled_removal_mask(
    train_coordinates: np.ndarray,
    train_clusters: np.ndarray,
    centers: np.ndarray,
    selected_clusters: np.ndarray,
    removal_fraction: float,
) -> np.ndarray:
    """Remove the central portion of each selected region, leaving boundary seeds."""

    removed = np.zeros(train_coordinates.shape[0], dtype=bool)
    for cluster in selected_clusters:
        rows = np.flatnonzero(train_clusters == int(cluster))
        count = max(1, int(np.floor(rows.size * float(removal_fraction))))
        distances = np.linalg.norm(train_coordinates[rows] - centers[int(cluster)], axis=1)
        removed[rows[np.argsort(distances)[:count]]] = True
    return removed


def _nearest_distances(reference: np.ndarray, query: np.ndarray, neighbors: int) -> np.ndarray:
    k = min(max(1, int(neighbors)), reference.shape[0])
    estimator = NearestNeighbors(n_neighbors=k).fit(reference)
    distances, _ = estimator.kneighbors(query)
    return distances.mean(axis=1).astype(np.float32)


def build_cluster_gap_scores(
    gap_coordinates: np.ndarray,
    validation_coordinates: np.ndarray,
    validation_clusters: np.ndarray,
    validation_histories: np.ndarray,
    snapshots: np.ndarray,
    cluster_count: int,
    neighbors: int,
) -> Dict[str, np.ndarray]:
    """Compute history-only coverage and single-run model dynamics per region."""

    coverage_sample = _nearest_distances(gap_coordinates, validation_coordinates, neighbors)
    history_scale = np.mean(np.std(validation_histories, axis=1), axis=1)
    prediction_variation = np.mean(np.std(snapshots, axis=0), axis=(1, 2))
    dynamics_sample = prediction_variation / np.clip(history_scale, 1.0e-4, None)

    coverage = np.full(cluster_count, np.nan, dtype=np.float32)
    dynamics = np.full(cluster_count, np.nan, dtype=np.float32)
    demand = np.zeros(cluster_count, dtype=np.float32)
    counts = np.bincount(validation_clusters, minlength=cluster_count)
    for cluster in range(cluster_count):
        rows = validation_clusters == cluster
        if np.any(rows):
            coverage[cluster] = float(np.median(coverage_sample[rows]))
            dynamics[cluster] = float(np.mean(dynamics_sample[rows]))
            demand[cluster] = float(np.mean(rows))
    valid = counts > 0
    coverage_rank = rank01(coverage, valid)
    dynamics_rank = rank01(dynamics, valid)
    demand_rank = rank01(demand, valid)
    score = coverage_rank * dynamics_rank * np.sqrt(np.clip(demand_rank, 0.0, 1.0))
    return {
        "score": score.astype(np.float32),
        "coverage": coverage,
        "dynamics": dynamics,
        "demand": demand,
        "coverage_rank": coverage_rank,
        "dynamics_rank": dynamics_rank,
        "demand_rank": demand_rank,
        "sample_coverage": coverage_sample,
        "sample_dynamics": dynamics_sample.astype(np.float32),
    }


def _region_metrics(
    full_prediction: np.ndarray,
    group_predictions: Mapping[str, np.ndarray],
    validation_y: np.ndarray,
    validation_clusters: np.ndarray,
    selected_clusters: np.ndarray,
) -> Dict[str, Any]:
    full_error = sample_errors(full_prediction, validation_y)["mae"]
    selected_mask = np.isin(validation_clusters, selected_clusters)
    summary: Dict[str, Any] = {}
    for group, prediction in group_predictions.items():
        errors = sample_errors(prediction, validation_y)["mae"]
        summary[group] = {
            "overall_mae": float(np.mean(errors)),
            "hole_mae": float(np.mean(errors[selected_mask])),
            "per_hole_mae": {
                str(int(cluster)): float(np.mean(errors[validation_clusters == cluster]))
                for cluster in selected_clusters
            },
        }
    gap_error = sample_errors(group_predictions["Gap"], validation_y)["mae"]
    damage = np.full(int(np.max(validation_clusters)) + 1, np.nan, dtype=np.float32)
    for cluster in selected_clusters:
        rows = validation_clusters == int(cluster)
        damage[int(cluster)] = float(np.mean(gap_error[rows] - full_error[rows]))
    return {"groups": summary, "damage": damage, "selected_validation_count": int(np.count_nonzero(selected_mask))}


def _allocate_budget(scores: np.ndarray, clusters: np.ndarray, budget: int) -> Dict[int, int]:
    values = np.clip(np.asarray(scores[clusters], dtype=np.float64), 0.0, None) + 0.05
    weights = values / values.sum()
    raw = weights * int(budget)
    counts = np.floor(raw).astype(int)
    remainder = int(budget) - int(counts.sum())
    if remainder:
        for position in np.argsort(raw - counts)[-remainder:]:
            counts[position] += 1
    return {int(cluster): int(count) for cluster, count in zip(clusters, counts)}


def _history_transformer(train_x: np.ndarray, dimensions: int) -> tuple[StandardScaler, PCA]:
    features, _ = build_tail_detector_features(train_x, pred_len=24)
    scaler = StandardScaler().fit(features)
    pca = PCA(n_components=int(dimensions), random_state=0).fit(scaler.transform(features))
    return scaler, pca


def _transform_histories(
    histories: np.ndarray,
    pred_len: int,
    scaler: StandardScaler,
    pca: PCA,
) -> np.ndarray:
    features, _ = build_tail_detector_features(histories, pred_len=pred_len)
    return pca.transform(scaler.transform(features)).astype(np.float32)


def synthesize_residual_rag(
    model: torch.nn.Module,
    gap_x: np.ndarray,
    gap_y: np.ndarray,
    gap_starts: np.ndarray,
    gap_coordinates: np.ndarray,
    gap_clusters: np.ndarray,
    validation_coordinates: np.ndarray,
    validation_clusters: np.ndarray,
    selected_clusters: np.ndarray,
    cluster_scores: np.ndarray,
    config: Mapping[str, Any],
    scaler: StandardScaler,
    pca: PCA,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate gap-local samples from causal neighbors and model residuals."""

    retrieval = config["retrieval"]
    training = config["training"]
    pred_len = int(config["window"]["pred_len"])
    span = int(config["window"]["seq_len"]) + pred_len
    budget = max(1, int(round(gap_x.shape[0] * float(retrieval["synthesis_budget_fraction"]))))
    allocation = _allocate_budget(cluster_scores, selected_clusters, budget)
    neighbor_rows, _ = causal_topk_neighbors(
        gap_coordinates,
        gap_coordinates,
        gap_starts,
        gap_starts,
        window_span=span,
        topk=int(retrieval["topk"]),
    )
    valid_neighbor = np.any(neighbor_rows >= 0, axis=1)
    gap_prediction = _predict(model, gap_x, int(training["eval_batch_size"]))
    residuals = gap_y - gap_prediction
    rng = np.random.default_rng(int(seed) + 307)

    candidate_x = []
    candidate_residual = []
    candidate_seed = []
    candidate_neighbor = []
    candidate_cluster = []
    multiplier = int(retrieval["candidate_multiplier"])
    for cluster in selected_clusters:
        eligible = np.flatnonzero((gap_clusters == int(cluster)) & valid_neighbor)
        if eligible.size == 0:
            continue
        target_count = allocation[int(cluster)] * multiplier
        for _ in range(target_count):
            seed_row = int(rng.choice(eligible))
            candidates = neighbor_rows[seed_row]
            candidates = candidates[candidates >= 0]
            if candidates.size == 0:
                continue
            seed_history = gap_x[seed_row]
            seed_future = gap_y[seed_row]
            seed_mean = seed_history.mean(axis=0, keepdims=True)
            seed_std = np.clip(seed_history.std(axis=0, keepdims=True), 1.0e-6, None)
            histories = gap_x[candidates]
            futures = gap_y[candidates]
            means = histories.mean(axis=1, keepdims=True)
            stds = np.clip(histories.std(axis=1, keepdims=True), 1.0e-6, None)
            aligned_x = (histories - means) / stds * seed_std[None, :, :] + seed_mean[None, :, :]
            aligned_y = (futures - means) / stds * seed_std[None, :, :] + seed_mean[None, :, :]
            consistency = np.mean(np.abs((aligned_y - seed_future[None, :, :]) / seed_std[None, :, :]), axis=(1, 2))
            compatible = np.argsort(consistency)[: min(3, candidates.size)]
            choice_position = int(rng.choice(compatible))
            neighbor_row = int(candidates[choice_position])
            alpha = float(rng.uniform(float(retrieval["alpha_min"]), float(retrieval["alpha_max"])))
            synthetic_history = seed_history + alpha * (aligned_x[choice_position] - seed_history)
            scale_ratio = seed_std / stds[choice_position]
            aligned_neighbor_residual = residuals[neighbor_row] * scale_ratio
            residual_weight = float(retrieval["residual_neighbor_weight"])
            residual_target = (1.0 - residual_weight) * residuals[seed_row] + residual_weight * aligned_neighbor_residual
            candidate_x.append(synthetic_history.astype(np.float32))
            candidate_residual.append(residual_target.astype(np.float32))
            candidate_seed.append(seed_row)
            candidate_neighbor.append(neighbor_row)
            candidate_cluster.append(int(cluster))

    if not candidate_x:
        raise RuntimeError("No causal RAG candidates could be generated")
    pool_x = np.stack(candidate_x)
    pool_residual = np.stack(candidate_residual)
    pool_seed = np.asarray(candidate_seed, dtype=np.int64)
    pool_neighbor = np.asarray(candidate_neighbor, dtype=np.int64)
    pool_cluster = np.asarray(candidate_cluster, dtype=np.int64)
    pool_coordinates = _transform_histories(pool_x, pred_len, scaler, pca)
    # Real-manifold threshold is based only on the available Gap training set.
    real_nn = NearestNeighbors(n_neighbors=2).fit(gap_coordinates)
    real_distances, _ = real_nn.kneighbors(gap_coordinates)
    manifold_threshold = float(np.quantile(real_distances[:, 1], 0.99))
    pool_real_distance = _nearest_distances(gap_coordinates, pool_coordinates, 1)
    valid = pool_real_distance <= manifold_threshold

    selected_pool = []
    final_allocation: Dict[int, int] = {}
    for cluster in selected_clusters:
        candidates = np.flatnonzero((pool_cluster == int(cluster)) & valid)
        need = allocation[int(cluster)]
        if candidates.size == 0:
            final_allocation[int(cluster)] = 0
            continue
        target_val = validation_coordinates[validation_clusters == int(cluster)]
        distance_to_target = _nearest_distances(target_val, pool_coordinates[candidates], 1)
        chosen = candidates[np.argsort(distance_to_target)[: min(need, candidates.size)]]
        selected_pool.extend(chosen.tolist())
        final_allocation[int(cluster)] = int(chosen.size)
    selected_pool_array = np.asarray(selected_pool, dtype=np.int64)
    if selected_pool_array.size < max(32, budget // 2):
        raise RuntimeError(
            f"Only {selected_pool_array.size}/{budget} RAG candidates passed filters; insufficient for a fair POC"
        )

    synthetic_x = pool_x[selected_pool_array]
    synthetic_coordinates = pool_coordinates[selected_pool_array]
    synthetic_prediction = _predict(model, synthetic_x, int(training["eval_batch_size"]))
    synthetic_y = synthetic_prediction + pool_residual[selected_pool_array]
    selected_seed = pool_seed[selected_pool_array]

    selected_validation = np.isin(validation_clusters, selected_clusters)
    before = _nearest_distances(gap_coordinates, validation_coordinates[selected_validation], int(config["atlas"]["knn"]))
    augmented_coordinates = np.concatenate([gap_coordinates, synthetic_coordinates], axis=0)
    after = _nearest_distances(
        augmented_coordinates,
        validation_coordinates[selected_validation],
        int(config["atlas"]["knn"]),
    )
    coverage_gain = float((np.mean(before) - np.mean(after)) / max(float(np.mean(before)), EPS))
    metadata = {
        "requested_budget": budget,
        "generated": int(synthetic_x.shape[0]),
        "requested_allocation": allocation,
        "final_allocation": final_allocation,
        "candidate_pool": int(pool_x.shape[0]),
        "manifold_threshold": manifold_threshold,
        "manifold_precision": float(np.mean(pool_real_distance[selected_pool_array] <= manifold_threshold)),
        "coverage_distance_before": float(np.mean(before)),
        "coverage_distance_after": float(np.mean(after)),
        "coverage_gain": coverage_gain,
        "seed_rows": selected_seed,
        "neighbor_rows": pool_neighbor[selected_pool_array],
        "cluster": pool_cluster[selected_pool_array],
    }
    return synthetic_x, synthetic_y.astype(np.float32), synthetic_coordinates, metadata


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    value = spearmanr(left[mask], right[mask]).correlation
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def _save_run(
    run_dir: Path,
    model: torch.nn.Module,
    prediction: np.ndarray,
    snapshots: np.ndarray,
    metadata: Mapping[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "checkpoint.pth")
    np.savez_compressed(run_dir / "predictions.npz", validation=prediction, snapshots=snapshots)
    _write_json(run_dir / "training.json", metadata)


def _load_run(
    run_dir: Path,
    model_name: str,
    config: Mapping[str, Any],
    channels: int,
) -> tuple[torch.nn.Module, np.ndarray, np.ndarray, Dict[str, Any]]:
    model = _build_model(model_name, config, channels)
    try:
        state = torch.load(run_dir / "checkpoint.pth", map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(run_dir / "checkpoint.pth", map_location="cpu")
    model.load_state_dict(state)
    arrays = np.load(run_dir / "predictions.npz")
    metadata = json.loads((run_dir / "training.json").read_text())
    return model, arrays["validation"], arrays["snapshots"], metadata


def _plot_atlas(
    figures: Path,
    full_coordinates: np.ndarray,
    gap_mask: np.ndarray,
    validation_coordinates: np.ndarray,
    validation_clusters: np.ndarray,
    selected_clusters: np.ndarray,
    centers: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    ax.scatter(full_coordinates[gap_mask, 0], full_coordinates[gap_mask, 1], s=5, c="#aab2bd", alpha=0.28, label="Gap train retained")
    ax.scatter(full_coordinates[~gap_mask, 0], full_coordinates[~gap_mask, 1], s=12, facecolors="none", edgecolors="#d64b4b", linewidths=0.55, alpha=0.65, label="Removed train")
    val_mask = np.isin(validation_clusters, selected_clusters)
    ax.scatter(validation_coordinates[val_mask, 0], validation_coordinates[val_mask, 1], s=7, c="#2171b5", alpha=0.28, label="Validation demand")
    for number, cluster in enumerate(selected_clusters, start=1):
        center = centers[int(cluster), :2]
        ax.annotate(f"H{number} / c{int(cluster)}", center, fontsize=10, fontweight="bold", color="#7a1515")
    ax.set(title="Controlled holes in the shared ETTh1 history atlas", xlabel="PCA component 1", ylabel="PCA component 2")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(figures / "controlled_gap_atlas.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.0))
    for number, (ax, cluster) in enumerate(zip(axes.flat, selected_clusters), start=1):
        train_rows = np.linalg.norm(full_coordinates - centers[int(cluster)], axis=1)
        radius = float(np.quantile(train_rows, 0.18))
        local_train = train_rows <= radius
        local_validation = np.linalg.norm(validation_coordinates - centers[int(cluster)], axis=1) <= radius
        ax.scatter(
            full_coordinates[local_train & gap_mask, 0],
            full_coordinates[local_train & gap_mask, 1],
            s=8,
            c="#9aa4af",
            alpha=0.35,
            label="Retained",
        )
        ax.scatter(
            full_coordinates[local_train & ~gap_mask, 0],
            full_coordinates[local_train & ~gap_mask, 1],
            s=16,
            facecolors="none",
            edgecolors="#d64b4b",
            linewidths=0.65,
            alpha=0.75,
            label="Removed",
        )
        selected_validation = local_validation & (validation_clusters == int(cluster))
        ax.scatter(
            validation_coordinates[selected_validation, 0],
            validation_coordinates[selected_validation, 1],
            s=9,
            c="#2171b5",
            alpha=0.35,
            label="Validation",
        )
        ax.set_title(f"H{number} / cluster {int(cluster)}")
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.grid(alpha=0.15)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Local views of the four controlled holes")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figures / "controlled_gap_local_views.png", dpi=180)
    plt.close(fig)


def _plot_model_maps(
    figures: Path,
    full_coordinates: np.ndarray,
    validation_coordinates: np.ndarray,
    validation_clusters: np.ndarray,
    selected_clusters: np.ndarray,
    centers: np.ndarray,
    model_results: Mapping[str, Mapping[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharex=True, sharey=True)
    norm = Normalize(vmin=0.0, vmax=1.0)
    scatter = None
    for ax, model_name in zip(axes, MODEL_NAMES):
        score = np.asarray(model_results[model_name]["gap_components"]["score"])
        damage = np.asarray(model_results[model_name]["metrics"]["damage"])
        ax.scatter(full_coordinates[:, 0], full_coordinates[:, 1], s=3, c="#c7ccd1", alpha=0.13)
        point_score = score[validation_clusters]
        scatter = ax.scatter(
            validation_coordinates[:, 0], validation_coordinates[:, 1], c=point_score,
            cmap="viridis", norm=norm, s=7, alpha=0.55,
        )
        for number, cluster in enumerate(selected_clusters, start=1):
            center = centers[int(cluster), :2]
            ax.annotate(
                f"H{number}\nG={score[int(cluster)]:.2f}\nΔ={damage[int(cluster)]:+.3f}",
                center, fontsize=8, ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#555", "alpha": 0.82},
            )
        ax.set_title(model_name)
        ax.set_xlabel("PCA component 1")
        ax.grid(alpha=0.12)
    axes[0].set_ylabel("PCA component 2")
    fig.suptitle("Same data atlas, model-conditioned gap scores (labels excluded from scoring)")
    if scatter is not None:
        fig.colorbar(scatter, ax=axes, fraction=0.025, pad=0.02, label="Gap score")
    fig.subplots_adjust(left=0.07, right=0.91, bottom=0.11, top=0.87, wspace=0.08)
    fig.savefig(figures / "model_conditioned_gap_maps.png", dpi=180)
    plt.close(fig)


def _plot_coverage(
    figures: Path,
    full_coordinates: np.ndarray,
    gap_mask: np.ndarray,
    synthetic_coordinates: Mapping[str, np.ndarray],
    coverage_gains: Mapping[str, float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), sharex=True, sharey=True)
    for ax, model_name in zip(axes, MODEL_NAMES):
        ax.scatter(full_coordinates[gap_mask, 0], full_coordinates[gap_mask, 1], s=4, c="#aab2bd", alpha=0.2, label="Available train")
        ax.scatter(full_coordinates[~gap_mask, 0], full_coordinates[~gap_mask, 1], s=9, facecolors="none", edgecolors="#d64b4b", linewidths=0.45, alpha=0.35, label="Removed")
        syn = synthetic_coordinates[model_name]
        ax.scatter(syn[:, 0], syn[:, 1], s=11, c="#1b9e77", alpha=0.6, label="RAG-Fill")
        ax.set_title(f"{model_name}: coverage gain {coverage_gains[model_name] * 100:.1f}%")
        ax.set_xlabel("PCA component 1")
        ax.grid(alpha=0.12)
    axes[0].set_ylabel("PCA component 2")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("Controlled gaps before and after model-specific RAG fill")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures / "rag_coverage_before_after.png", dpi=180)
    plt.close(fig)


def _plot_performance(figures: Path, model_results: Mapping[str, Mapping[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    colors = ["#4c78a8", "#e45756", "#f2cf5b", "#54a24b"]
    x = np.arange(len(GROUPS))
    for ax, model_name in zip(axes, MODEL_NAMES):
        groups = model_results[model_name]["metrics"]["groups"]
        hole = np.asarray([groups[group]["hole_mae"] for group in GROUPS])
        overall = np.asarray([groups[group]["overall_mae"] for group in GROUPS])
        width = 0.36
        ax.bar(x - width / 2, hole, width, color=colors, alpha=0.95, label="Hole-region MAE")
        ax.bar(x + width / 2, overall, width, color=colors, alpha=0.42, hatch="//", label="Overall MAE")
        for position, value in enumerate(hole):
            ax.text(position - width / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, GROUPS)
        ax.set_ylabel("MAE (lower is better)")
        ax.set_title(model_name)
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Does gap-targeted RAG recover the controlled-hole loss?")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures / "poc_forecasting_results.png", dpi=180)
    plt.close(fig)


def _plot_score_damage(
    figures: Path,
    selected_clusters: np.ndarray,
    model_results: Mapping[str, Mapping[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.1), sharey=True)
    for ax, model_name in zip(axes, MODEL_NAMES):
        score = np.asarray(model_results[model_name]["gap_components"]["score"])[selected_clusters]
        damage = np.asarray(model_results[model_name]["metrics"]["damage"])[selected_clusters]
        ax.scatter(score, damage, s=70, c="#4c78a8")
        for number, (x_value, y_value) in enumerate(zip(score, damage), start=1):
            ax.annotate(f"H{number}", (x_value, y_value), xytext=(5, 5), textcoords="offset points", fontsize=9)
        correlation = _finite_spearman(score, damage)
        ax.set_title(f"{model_name}: Spearman {correlation:.2f}")
        ax.set_xlabel("History-only gap score")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Causal hole damage: Gap MAE − Full MAE")
    fig.suptitle("Does the label-free gap score identify regions harmed by data removal?")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures / "gap_score_vs_causal_damage.png", dpi=180)
    plt.close(fig)


def _evaluate_gates(
    config: Mapping[str, Any],
    model_results: Mapping[str, Mapping[str, Any]],
    selected_clusters: np.ndarray,
) -> Dict[str, Any]:
    gates = config["gates"]
    evaluation: Dict[str, Any] = {}
    score_rankings = {}
    damage_rankings = {}
    for model_name in MODEL_NAMES:
        result = model_results[model_name]
        score = np.asarray(result["gap_components"]["score"])[selected_clusters]
        damage = np.asarray(result["metrics"]["damage"])[selected_clusters]
        region_spearman = _finite_spearman(score, damage)
        predicted_top2 = set(selected_clusters[np.argsort(score)[-2:]].tolist())
        actual_top = int(selected_clusters[int(np.argmax(damage))])
        groups = result["metrics"]["groups"]
        denominator = groups["Gap"]["hole_mae"] - groups["Full"]["hole_mae"]
        recovery = (
            (groups["Gap"]["hole_mae"] - groups["RAG-Fill"]["hole_mae"]) / denominator
            if denominator > EPS else float("nan")
        )
        replay_gain = groups["Replay"]["hole_mae"] - groups["RAG-Fill"]["hole_mae"]
        overall_degradation = (
            groups["RAG-Fill"]["overall_mae"] - groups["Gap"]["overall_mae"]
        ) / groups["Gap"]["overall_mae"]
        coverage_gain = float(result["synthesis"]["coverage_gain"])
        model_gates = {
            "region_spearman": region_spearman,
            "top2_contains_largest_damage": actual_top in predicted_top2,
            "coverage_gain": coverage_gain,
            "recovery_fraction": recovery,
            "rag_minus_replay_hole_mae_gain": replay_gain,
            "overall_relative_degradation": overall_degradation,
            "pass_region_spearman": bool(region_spearman >= float(gates["min_region_spearman"])),
            "pass_coverage_gain": bool(coverage_gain >= float(gates["min_coverage_gain"])),
            "pass_recovery": bool(recovery >= float(gates["min_recovery_fraction"])),
            "pass_replay": bool(replay_gain > 0.0),
            "pass_overall": bool(overall_degradation <= float(gates["max_overall_mae_degradation"])),
        }
        model_gates["all_model_gates_pass"] = bool(
            model_gates["pass_region_spearman"]
            and model_gates["top2_contains_largest_damage"]
            and model_gates["pass_coverage_gain"]
            and model_gates["pass_recovery"]
            and model_gates["pass_replay"]
            and model_gates["pass_overall"]
        )
        evaluation[model_name] = model_gates
        score_rankings[model_name] = selected_clusters[np.argsort(score)[::-1]].tolist()
        damage_rankings[model_name] = selected_clusters[np.argsort(damage)[::-1]].tolist()

    score_difference = any(
        left != right
        for left, right in zip(score_rankings["TSMixer"], score_rankings["PatchTST"])
    )
    damage_difference = any(
        left != right
        for left, right in zip(damage_rankings["TSMixer"], damage_rankings["PatchTST"])
    )
    evaluation["model_specificity"] = {
        "gap_rankings": score_rankings,
        "damage_rankings": damage_rankings,
        "gap_rankings_differ": score_difference,
        "damage_rankings_differ": damage_difference,
        "pass": bool(score_difference and damage_difference),
    }
    evaluation["poc_pass"] = bool(
        all(evaluation[name]["all_model_gates_pass"] for name in MODEL_NAMES)
        and evaluation["model_specificity"]["pass"]
    )
    return evaluation


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_root = _project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    figures = output_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "resolved_config.json", config)

    args = _data_args(config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, _ = collect_windows(validation_data)

    train_features, feature_names = build_tail_detector_features(
        train_x, pred_len=int(config["window"]["pred_len"])
    )
    validation_features, _ = build_tail_detector_features(
        validation_x, pred_len=int(config["window"]["pred_len"])
    )
    scaler = StandardScaler().fit(train_features)
    train_standard = scaler.transform(train_features)
    validation_standard = scaler.transform(validation_features)
    pca = PCA(n_components=int(config["atlas"]["compute_dimensions"]), random_state=int(config["experiment"]["seed"]))
    train_coordinates = pca.fit_transform(train_standard).astype(np.float32)
    validation_coordinates = pca.transform(validation_standard).astype(np.float32)
    kmeans = KMeans(
        n_clusters=int(config["atlas"]["clusters"]),
        random_state=int(config["experiment"]["seed"]),
        n_init=20,
    ).fit(train_coordinates)
    train_clusters = kmeans.labels_.astype(np.int64)
    validation_clusters = kmeans.predict(validation_coordinates).astype(np.int64)
    selected_clusters = choose_hole_clusters(
        train_coordinates,
        train_clusters,
        validation_clusters,
        kmeans.cluster_centers_,
        config,
    )
    removed = controlled_removal_mask(
        train_coordinates,
        train_clusters,
        kmeans.cluster_centers_,
        selected_clusters,
        float(config["atlas"]["removal_fraction"]),
    )
    gap_mask = ~removed
    gap_x, gap_y, gap_starts = train_x[gap_mask], train_y[gap_mask], train_starts[gap_mask]
    gap_coordinates = train_coordinates[gap_mask]
    gap_clusters = train_clusters[gap_mask]

    atlas_summary = {
        "feature_dimensions": len(feature_names),
        "pca_dimensions": int(train_coordinates.shape[1]),
        "pca_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "clusters": int(config["atlas"]["clusters"]),
        "selected_clusters": selected_clusters,
        "train_samples": int(train_x.shape[0]),
        "gap_train_samples": int(gap_x.shape[0]),
        "removed_samples": int(np.count_nonzero(removed)),
        "removed_fraction": float(np.mean(removed)),
        "selected_validation_samples": int(np.count_nonzero(np.isin(validation_clusters, selected_clusters))),
        "per_hole": {
            str(int(cluster)): {
                "train": int(np.count_nonzero(train_clusters == cluster)),
                "removed": int(np.count_nonzero(removed & (train_clusters == cluster))),
                "retained": int(np.count_nonzero(gap_mask & (train_clusters == cluster))),
                "validation": int(np.count_nonzero(validation_clusters == cluster)),
            }
            for cluster in selected_clusters
        },
    }
    _write_json(output_root / "atlas_summary.json", atlas_summary)
    np.savez_compressed(
        output_root / "atlas.npz",
        train_coordinates=train_coordinates,
        validation_coordinates=validation_coordinates,
        train_clusters=train_clusters,
        validation_clusters=validation_clusters,
        selected_clusters=selected_clusters,
        removed=removed,
        gap_mask=gap_mask,
        centers=kmeans.cluster_centers_.astype(np.float32),
    )
    _plot_atlas(
        figures,
        train_coordinates,
        gap_mask,
        validation_coordinates,
        validation_clusters,
        selected_clusters,
        kmeans.cluster_centers_,
    )
    print(f"Prepared atlas at {output_root}", flush=True)
    if cli.stage == "prepare":
        return

    model_results: Dict[str, Dict[str, Any]] = {}
    synthetic_coordinates_by_model: Dict[str, np.ndarray] = {}
    coverage_gains: Dict[str, float] = {}
    for model_name in MODEL_NAMES:
        print(f"\n=== {model_name} ===", flush=True)
        run_root = output_root / "runs" / model_name
        loaded: Dict[str, tuple[torch.nn.Module, np.ndarray, np.ndarray, Dict[str, Any]]] = {}
        for group, x_values, y_values, snapshots in (
            ("Full", train_x, train_y, False),
            ("Gap", gap_x, gap_y, True),
        ):
            run_dir = run_root / group
            complete = all((run_dir / name).exists() for name in ("checkpoint.pth", "predictions.npz", "training.json"))
            if complete and not cli.force:
                loaded[group] = _load_run(run_dir, model_name, config, train_x.shape[2])
            else:
                result = _train(
                    model_name,
                    x_values,
                    y_values,
                    validation_x,
                    config,
                    int(config["experiment"]["seed"]),
                    capture_snapshots=snapshots,
                )
                _save_run(run_dir, *result)
                loaded[group] = result

        gap_model, gap_prediction, gap_snapshots, _ = loaded["Gap"]
        gap_components = build_cluster_gap_scores(
            gap_coordinates,
            validation_coordinates,
            validation_clusters,
            validation_x,
            gap_snapshots,
            int(config["atlas"]["clusters"]),
            int(config["atlas"]["knn"]),
        )
        synth_x, synth_y, synth_coordinates, synthesis = synthesize_residual_rag(
            gap_model,
            gap_x,
            gap_y,
            gap_starts,
            gap_coordinates,
            gap_clusters,
            validation_coordinates,
            validation_clusters,
            selected_clusters,
            gap_components["score"],
            config,
            scaler,
            pca,
            int(config["experiment"]["seed"]),
        )
        replay_seed_rows = np.asarray(synthesis["seed_rows"], dtype=np.int64)
        auxiliary = {
            "Replay": (gap_x[replay_seed_rows], gap_y[replay_seed_rows]),
            "RAG-Fill": (synth_x, synth_y),
        }
        for group in ("Replay", "RAG-Fill"):
            run_dir = run_root / group
            complete = all((run_dir / name).exists() for name in ("checkpoint.pth", "predictions.npz", "training.json"))
            if complete and not cli.force:
                loaded[group] = _load_run(run_dir, model_name, config, train_x.shape[2])
            else:
                aux_x, aux_y = auxiliary[group]
                result = _train(
                    model_name,
                    gap_x,
                    gap_y,
                    validation_x,
                    config,
                    int(config["experiment"]["seed"]),
                    capture_snapshots=False,
                    auxiliary_x=aux_x,
                    auxiliary_y=aux_y,
                )
                _save_run(run_dir, *result)
                loaded[group] = result

        np.savez_compressed(
            run_root / "synthetic.npz",
            histories=synth_x,
            futures=synth_y,
            coordinates=synth_coordinates,
            replay_seed_rows=replay_seed_rows,
        )
        _write_json(run_root / "synthesis.json", synthesis)
        predictions = {group: loaded[group][1] for group in GROUPS}
        metrics = _region_metrics(
            loaded["Full"][1], predictions, validation_y, validation_clusters, selected_clusters
        )
        model_results[model_name] = {
            "gap_components": gap_components,
            "metrics": metrics,
            "synthesis": synthesis,
            "training": {group: loaded[group][3] for group in GROUPS},
        }
        synthetic_coordinates_by_model[model_name] = synth_coordinates
        coverage_gains[model_name] = float(synthesis["coverage_gain"])

    gates = _evaluate_gates(config, model_results, selected_clusters)
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "test_accessed": False,
        "atlas": atlas_summary,
        "models": model_results,
        "gates": gates,
    }
    _write_json(output_root / "summary.json", summary)
    _plot_model_maps(
        figures,
        train_coordinates,
        validation_coordinates,
        validation_clusters,
        selected_clusters,
        kmeans.cluster_centers_,
        model_results,
    )
    _plot_coverage(figures, train_coordinates, gap_mask, synthetic_coordinates_by_model, coverage_gains)
    _plot_performance(figures, model_results)
    _plot_score_damage(figures, selected_clusters, model_results)
    print(json.dumps(_json_ready(gates), ensure_ascii=False, indent=2), flush=True)
    print(f"Summary: {output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
