#!/usr/bin/env python3
"""Model-conditioned transition-coverage RAG augmentation experiment.

The target atlas is fitted from a frozen ordinary forecaster and complete real
training windows.  Validation futures are outcomes only: they never enter the
latent atlas, target mask, retrieval, donor selection, or synthesis.  The test
split is never constructed or read.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_hard_sample_geometry_study import (
    _cycle_rows,
    _data_args,
    _set_seed,
    build_model,
    predict_and_represent,
    sample_standardized_mae,
    scale_floor_from_train,
)
from tools.tail_synthesis_utils import (
    causal_topk_neighbors,
    collect_windows,
    synthesize_retrieved_transition_graft,
)


EPS = 1.0e-8
GROUPS = (
    "Base",
    "Transition-Replay",
    "Generic-Transition-RAG",
    "Model-Conditioned-Transition-RAG",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model-conditioned transition RAG POC")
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


def temporal_masks(count: int, fraction: float, gap: int) -> Dict[str, np.ndarray]:
    split = int(round(count * float(fraction)))
    left = int(gap) // 2
    right = int(gap) - left
    development = np.zeros(count, dtype=bool)
    confirmation = np.zeros(count, dtype=bool)
    development[: split - left] = True
    confirmation[split + right :] = True
    if min(np.count_nonzero(development), np.count_nonzero(confirmation)) < 100:
        raise ValueError("Temporal blocks are too small after the embargo")
    return {"development": development, "confirmation": confirmation}


def top_percent_mask(values: np.ndarray, segment: np.ndarray, percent: float) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(segment, dtype=bool) & np.isfinite(values))
    output = np.zeros(values.shape[0], dtype=bool)
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    output[rows[np.argsort(values[rows])[-count:]]] = True
    return output


def rank_fraction(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(np.argsort(array, kind="mergesort"), kind="mergesort")
    return ((order.astype(np.float32) + 1.0) / max(1, array.size)).astype(np.float32)


def normalized_transitions(
    histories: np.ndarray,
    futures: np.ndarray,
    scale_floor: np.ndarray,
) -> np.ndarray:
    scale = np.maximum(histories.std(axis=1), scale_floor[None, :])
    values = (futures - histories[:, -1:, :]) / scale[:, None, :]
    return values.reshape(histories.shape[0], -1).astype(np.float32)


def train_transition_novelty(
    transitions: np.ndarray,
    neighbors: np.ndarray,
    minimum_neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure leave-past-out transition novelty in model-latent neighborhoods."""

    novelty = np.full(transitions.shape[0], np.nan, dtype=np.float32)
    valid_count = np.sum(neighbors >= 0, axis=1).astype(np.int64)
    for row in np.flatnonzero(valid_count >= int(minimum_neighbors)):
        selected = neighbors[row, neighbors[row] >= 0]
        center = transitions[selected].mean(axis=0)
        novelty[row] = np.sqrt(np.mean((transitions[row] - center) ** 2))
    return novelty, valid_count


def reorder_neighbors_by_novelty(
    neighbors: np.ndarray,
    novelty: np.ndarray,
    seed_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Put the most transition-novel valid latent donor first for each seed."""

    output = np.full_like(neighbors, -1)
    selected_donor = np.full(seed_rows.shape[0], -1, dtype=np.int64)
    for position, row in enumerate(np.asarray(seed_rows, dtype=np.int64)):
        candidates = neighbors[row]
        candidates = candidates[(candidates >= 0) & np.isfinite(novelty[candidates])]
        if candidates.size == 0:
            continue
        order = np.argsort(novelty[candidates])[::-1]
        candidates = candidates[order]
        output[row, : candidates.size] = candidates
        selected_donor[position] = candidates[0]
    return output, selected_donor


def validation_risk_score(
    train_embedding: np.ndarray,
    validation_embedding: np.ndarray,
    train_novelty: np.ndarray,
    neighbors: int,
    distance_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """History-only risk from nearby train transition tails and latent distance."""

    count = min(int(neighbors), train_embedding.shape[0])
    distances, rows = NearestNeighbors(n_neighbors=count).fit(train_embedding).kneighbors(
        validation_embedding
    )
    finite = train_novelty[np.isfinite(train_novelty)]
    fallback = float(np.median(finite))
    neighbor_novelty = train_novelty[rows]
    neighbor_novelty = np.where(np.isfinite(neighbor_novelty), neighbor_novelty, fallback)
    novelty_demand = neighbor_novelty.mean(axis=1).astype(np.float32)
    latent_distance = distances.mean(axis=1).astype(np.float32)
    weight = float(distance_weight)
    score = (
        np.maximum(rank_fraction(novelty_demand), EPS) ** (1.0 - weight)
        * np.maximum(rank_fraction(latent_distance), EPS) ** weight
    ).astype(np.float32)
    return score, novelty_demand, latent_distance


def conditional_transition_coverage(
    reference_embedding: np.ndarray,
    reference_transition: np.ndarray,
    query_embedding: np.ndarray,
    query_transition: np.ndarray,
    neighbors: int,
) -> np.ndarray:
    """Oracle minimum transition distance among latent-near reference samples."""

    count = min(int(neighbors), reference_embedding.shape[0])
    rows = NearestNeighbors(n_neighbors=count).fit(reference_embedding).kneighbors(
        query_embedding, return_distance=False
    )
    output = np.empty(query_embedding.shape[0], dtype=np.float32)
    for start in range(0, query_embedding.shape[0], 256):
        end = min(query_embedding.shape[0], start + 256)
        candidate = reference_transition[rows[start:end]]
        delta = candidate - query_transition[start:end, None, :]
        rms = np.sqrt(np.mean(delta * delta, axis=2))
        output[start:end] = np.min(rms, axis=1)
    return output


def neighbor_target_affinity(
    train_embedding: np.ndarray,
    query_embedding: np.ndarray,
    target_train: np.ndarray,
    neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    count = min(int(neighbors), train_embedding.shape[0])
    distances, rows = NearestNeighbors(n_neighbors=count).fit(train_embedding).kneighbors(
        query_embedding
    )
    return target_train[rows].mean(axis=1).astype(np.float32), distances[:, 0].astype(np.float32)


def _relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / max(abs(control), EPS))


def _moving_block_bootstrap(
    control: np.ndarray,
    method: np.ndarray,
    mask: np.ndarray,
    block_length: int,
    replicates: int,
    seed: int,
) -> Dict[str, float]:
    left = np.asarray(control, dtype=np.float64)[mask]
    right = np.asarray(method, dtype=np.float64)[mask]
    block = min(int(block_length), left.size)
    starts = np.arange(left.size - block + 1)
    blocks_needed = int(np.ceil(left.size / block))
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(replicates)):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        rows = np.concatenate([np.arange(start, start + block) for start in chosen])[: left.size]
        values.append(_relative_improvement(float(np.mean(left[rows])), float(np.mean(right[rows]))))
    return {
        "mean_pct": _relative_improvement(float(np.mean(left)), float(np.mean(right))),
        "ci95_low_pct": float(np.quantile(values, 0.025)),
        "ci95_high_pct": float(np.quantile(values, 0.975)),
    }


def train_forecaster(
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    auxiliary: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    """Fixed-update training with full real exposure and optional auxiliary loss."""

    _set_seed(seed)
    model = build_model(model_name, train_x.shape[2], config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["training"]["learning_rate"])
    )
    real_rng = np.random.default_rng(int(seed) + 101)
    real_order = real_rng.permutation(train_x.shape[0])
    real_cursor = 0
    auxiliary_rng = np.random.default_rng(int(seed) + 211)
    if auxiliary is not None:
        auxiliary_x, auxiliary_y = auxiliary
        auxiliary_order = auxiliary_rng.permutation(auxiliary_x.shape[0])
        auxiliary_cursor = 0
    else:
        auxiliary_x = auxiliary_y = None
        auxiliary_order = np.empty(0, dtype=np.int64)
        auxiliary_cursor = 0

    updates = int(config["training"]["fixed_updates"])
    batch_size = int(config["training"]["batch_size"])
    auxiliary_batch = int(config["synthesis"]["auxiliary_batch_size"])
    auxiliary_weight = float(config["synthesis"]["auxiliary_loss_weight"])
    real_losses = []
    auxiliary_losses = []
    started = perf_counter()
    model.train()
    for _ in range(updates):
        rows, real_order, real_cursor = _cycle_rows(
            real_order, real_cursor, batch_size, real_rng
        )
        batch_x = torch.from_numpy(train_x[rows]).float()
        batch_y = torch.from_numpy(train_y[rows]).float()
        optimizer.zero_grad(set_to_none=True)
        real_prediction = model(batch_x, None, None, None)
        real_loss = torch.mean((real_prediction - batch_y) ** 2)
        loss = real_loss
        real_losses.append(float(real_loss.detach()))
        if auxiliary_x is not None and auxiliary_y is not None:
            aux_rows, auxiliary_order, auxiliary_cursor = _cycle_rows(
                auxiliary_order,
                auxiliary_cursor,
                auxiliary_batch,
                auxiliary_rng,
            )
            aux_x = torch.from_numpy(auxiliary_x[aux_rows]).float()
            aux_y = torch.from_numpy(auxiliary_y[aux_rows]).float()
            auxiliary_loss = torch.mean((model(aux_x, None, None, None) - aux_y) ** 2)
            auxiliary_losses.append(float(auxiliary_loss.detach()))
            loss = real_loss + auxiliary_weight * auxiliary_loss
        loss.backward()
        optimizer.step()

    return model, {
        "updates": updates,
        "real_batch_size": batch_size,
        "real_sample_draws": int(updates * batch_size),
        "auxiliary_batch_size": auxiliary_batch if auxiliary is not None else 0,
        "auxiliary_sample_draws": int(updates * auxiliary_batch) if auxiliary is not None else 0,
        "auxiliary_loss_weight": auxiliary_weight if auxiliary is not None else 0.0,
        "final_100_real_mse": float(np.mean(real_losses[-100:])),
        "final_100_auxiliary_mse": (
            float(np.mean(auxiliary_losses[-100:])) if auxiliary_losses else None
        ),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "wall_seconds": float(perf_counter() - started),
    }


def train_or_load_anchor(
    dataset_name: str,
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    config: Mapping[str, Any],
    combo_dir: Path,
    force: bool,
) -> tuple[torch.nn.Module, Dict[str, np.ndarray], Dict[str, Any]]:
    anchor_dir = combo_dir / "anchor"
    checkpoint = anchor_dir / "checkpoint.pth"
    artifact_path = anchor_dir / "artifacts.npz"
    training_path = anchor_dir / "training.json"
    seed = int(config["experiment"]["anchor_seed"])
    model = build_model(model_name, train_x.shape[2], config)
    if checkpoint.exists() and artifact_path.exists() and training_path.exists() and not force:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        with np.load(artifact_path, allow_pickle=False) as bundle:
            artifacts = {name: np.asarray(bundle[name], dtype=np.float32) for name in bundle.files}
        return model.eval(), artifacts, json.loads(training_path.read_text())

    anchor_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training anchor {dataset_name}::{model_name} seed={seed}", flush=True)
    model, training = train_forecaster(model_name, train_x, train_y, config, seed)
    evaluation_batch = int(config["training"]["eval_batch_size"])
    pool_bins = int(config["atlas"]["representation_pool_bins"])
    _, train_representation = predict_and_represent(
        model_name, model, train_x, evaluation_batch, pool_bins
    )
    validation_prediction, validation_representation = predict_and_represent(
        model_name, model, validation_x, evaluation_batch, pool_bins
    )
    artifacts = {
        "train_representation": train_representation,
        "validation_representation": validation_representation,
        "validation_prediction": validation_prediction,
    }
    torch.save(model.state_dict(), checkpoint)
    np.savez_compressed(artifact_path, **artifacts)
    _write_json(
        training_path,
        {
            **training,
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "test_accessed": False,
        },
    )
    return model.eval(), artifacts, {**training, "test_accessed": False}


def forecast_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    masks: Mapping[str, np.ndarray],
    target_masks: Mapping[str, np.ndarray],
) -> tuple[Dict[str, Any], np.ndarray]:
    errors = sample_standardized_mae(prediction, target)
    output: Dict[str, Any] = {}
    for segment, mask in masks.items():
        selected = target_masks[segment]
        head = mask & ~selected
        output[segment] = {
            "overall_mae": float(np.mean(errors[mask])),
            "target_mae": float(np.mean(errors[selected])),
            "head_mae": float(np.mean(errors[head])),
            "overall_count": int(np.count_nonzero(mask)),
            "target_count": int(np.count_nonzero(selected)),
        }
    return output, errors


def run_training_group(
    group: str,
    seed: int,
    dataset_name: str,
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    masks: Mapping[str, np.ndarray],
    target_masks: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    combo_dir: Path,
    auxiliary: tuple[np.ndarray, np.ndarray] | None,
    anchor_artifacts: Mapping[str, np.ndarray],
    anchor_training: Mapping[str, Any],
    force: bool,
) -> Dict[str, Any]:
    run_dir = combo_dir / "runs" / group / str(seed)
    result_path = run_dir / "results.json"
    prediction_path = run_dir / "predictions.npz"
    if result_path.exists() and prediction_path.exists() and not force:
        return json.loads(result_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)

    anchor_seed = int(config["experiment"]["anchor_seed"])
    if group == "Base" and int(seed) == anchor_seed and not force:
        prediction = np.asarray(anchor_artifacts["validation_prediction"], dtype=np.float32)
        training = dict(anchor_training)
        training["reused_as_frozen_atlas"] = True
    else:
        print(f"Training {dataset_name}::{model_name} {group} seed={seed}", flush=True)
        model, training = train_forecaster(
            model_name, train_x, train_y, config, int(seed), auxiliary
        )
        prediction, _ = predict_and_represent(
            model_name,
            model,
            validation_x,
            int(config["training"]["eval_batch_size"]),
            int(config["atlas"]["representation_pool_bins"]),
        )
        torch.save(model.state_dict(), run_dir / "checkpoint.pth")
        del model
    metrics, errors = forecast_metrics(prediction, validation_y, masks, target_masks)
    np.savez_compressed(prediction_path, validation=prediction, sample_mae=errors)
    result = {
        "group": group,
        "seed": int(seed),
        "training": training,
        "metrics": metrics,
        "test_accessed": False,
    }
    _write_json(result_path, result)
    return result


def discovery_metrics(
    errors: np.ndarray,
    risk: np.ndarray,
    masks: Mapping[str, np.ndarray],
    target_masks: Mapping[str, np.ndarray],
    hard_percent: float,
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for segment, mask in masks.items():
        target = target_masks[segment]
        hard = top_percent_mask(errors, mask, hard_percent)
        output[segment] = {
            "samples": int(np.count_nonzero(target)),
            "sample_fraction": float(np.mean(target[mask])),
            "overall_mae": float(np.mean(errors[mask])),
            "target_mae": float(np.mean(errors[target])),
            "error_lift": float(np.mean(errors[target]) / np.mean(errors[mask])),
            "hard_enrichment": float(np.mean(hard[target]) / np.mean(hard[mask])),
            "risk_error_spearman": float(spearmanr(risk[mask], errors[mask]).statistic),
        }
    return output


def synthesis_summary(
    train_embedding: np.ndarray,
    synthetic_embedding: np.ndarray,
    target_train_mask: np.ndarray,
    synthetic_transition: np.ndarray,
    train_transition: np.ndarray,
    latent_neighbors: int,
) -> Dict[str, Any]:
    affinity, nearest_distance = neighbor_target_affinity(
        train_embedding,
        synthetic_embedding,
        target_train_mask,
        neighbors=5,
    )
    rows = NearestNeighbors(
        n_neighbors=min(int(latent_neighbors), train_embedding.shape[0])
    ).fit(train_embedding).kneighbors(synthetic_embedding, return_distance=False)
    center = train_transition[rows].mean(axis=1)
    novelty = np.sqrt(np.mean((synthetic_transition - center) ** 2, axis=1))
    return {
        "samples": int(synthetic_embedding.shape[0]),
        "target_train_affinity_mean": float(np.mean(affinity)),
        "target_train_affinity_median": float(np.median(affinity)),
        "nearest_train_latent_distance_mean": float(np.mean(nearest_distance)),
        "nearest_train_latent_distance_median": float(np.median(nearest_distance)),
        "transition_novelty_mean": float(np.mean(novelty)),
        "transition_novelty_median": float(np.median(novelty)),
    }


def coverage_summary(
    distances: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
    target_masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for segment, mask in masks.items():
        output[segment] = {}
        for group, values in distances.items():
            output[segment][group] = {
                "overall_distance": float(np.mean(values[mask])),
                "target_distance": float(np.mean(values[target_masks[segment]])),
            }
        base = output[segment]["Base"]["target_distance"]
        output[segment]["target_improvement_vs_base_pct"] = {
            group: _relative_improvement(base, output[segment][group]["target_distance"])
            for group in distances
        }
    return output


def aggregate_training_results(
    run_results: Mapping[str, Mapping[str, Any]],
    combo_dir: Path,
    masks: Mapping[str, np.ndarray],
    target_masks: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    coverage: Mapping[str, Any],
    discovery: Mapping[str, Any],
) -> Dict[str, Any]:
    seed_labels = [str(seed) for seed in config["experiment"]["seeds"]]
    aggregate: Dict[str, Any] = {}
    mean_errors: Dict[str, np.ndarray] = {}
    for group in GROUPS:
        errors = [
            np.load(
                combo_dir / "runs" / group / seed / "predictions.npz",
                allow_pickle=False,
            )["sample_mae"]
            for seed in seed_labels
        ]
        mean_errors[group] = np.mean(np.stack(errors, axis=0), axis=0)
        aggregate[group] = {}
        for metric in ("overall_mae", "target_mae", "head_mae"):
            values = np.asarray(
                [
                    run_results[group][seed]["metrics"]["confirmation"][metric]
                    for seed in seed_labels
                ],
                dtype=np.float64,
            )
            aggregate[group][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "by_seed": {seed: float(value) for seed, value in zip(seed_labels, values)},
            }

    target_group = "Model-Conditioned-Transition-RAG"
    comparisons: Dict[str, Any] = {}
    confirmation_target = target_masks["confirmation"]
    for control in ("Base", "Transition-Replay", "Generic-Transition-RAG"):
        comparisons[control] = {
            metric: _relative_improvement(
                aggregate[control][metric]["mean"],
                aggregate[target_group][metric]["mean"],
            )
            for metric in ("overall_mae", "target_mae", "head_mae")
        }
        comparisons[control]["target_block_bootstrap"] = _moving_block_bootstrap(
            mean_errors[control],
            mean_errors[target_group],
            confirmation_target,
            int(config["evaluation"]["bootstrap_block_length"]),
            int(config["evaluation"]["bootstrap_replicates"]),
            41000 + sum(ord(char) for char in control),
        )

    base_seed = aggregate["Base"]["target_mae"]["by_seed"]
    target_seed = aggregate[target_group]["target_mae"]["by_seed"]
    positive_seeds = sum(target_seed[seed] < base_seed[seed] for seed in seed_labels)
    gates = config["gates"]
    coverage_confirmation = coverage["confirmation"]
    target_coverage_gain = coverage_confirmation["target_improvement_vs_base_pct"][
        target_group
    ]
    generic_coverage_gain = coverage_confirmation["target_improvement_vs_base_pct"][
        "Generic-Transition-RAG"
    ]
    gate = {
        "confirmation_error_lift": discovery["confirmation"]["error_lift"],
        "confirmation_hard_enrichment": discovery["confirmation"]["hard_enrichment"],
        "target_coverage_improvement_vs_base_pct": target_coverage_gain,
        "target_coverage_advantage_vs_generic_pct": target_coverage_gain - generic_coverage_gain,
        "target_mae_improvement_vs_base_pct": comparisons["Base"]["target_mae"],
        "overall_mae_improvement_vs_base_pct": comparisons["Base"]["overall_mae"],
        "target_mae_improvement_vs_replay_pct": comparisons["Transition-Replay"][
            "target_mae"
        ],
        "target_mae_improvement_vs_generic_pct": comparisons[
            "Generic-Transition-RAG"
        ]["target_mae"],
        "positive_seeds_vs_base": int(positive_seeds),
        "head_degradation_vs_base_pct": -comparisons["Base"]["head_mae"],
    }
    gate["passed"] = bool(
        gate["confirmation_error_lift"] >= float(gates["confirmation_error_lift_min"])
        and gate["confirmation_hard_enrichment"]
        >= float(gates["confirmation_hard_enrichment_min"])
        and gate["target_coverage_improvement_vs_base_pct"]
        > float(gates["target_coverage_improvement_vs_base_min_pct"])
        and gate["target_coverage_advantage_vs_generic_pct"]
        > float(gates["target_coverage_advantage_vs_generic_min_pct"])
        and gate["target_mae_improvement_vs_base_pct"]
        >= float(gates["target_mae_improvement_vs_base_min_pct"])
        and gate["overall_mae_improvement_vs_base_pct"]
        >= float(gates["overall_mae_improvement_vs_base_min_pct"])
        and gate["target_mae_improvement_vs_replay_pct"]
        > float(gates["target_mae_improvement_vs_replay_min_pct"])
        and gate["target_mae_improvement_vs_generic_pct"]
        > float(gates["target_mae_improvement_vs_generic_min_pct"])
        and gate["positive_seeds_vs_base"] >= int(gates["positive_seeds_vs_base_min"])
        and gate["head_degradation_vs_base_pct"]
        <= float(gates["head_degradation_vs_base_max_pct"])
    )
    return {"aggregate": aggregate, "comparisons": comparisons, "gate": gate}


def plot_atlas(
    validation_embedding: np.ndarray,
    errors: np.ndarray,
    target_masks: Mapping[str, np.ndarray],
    combo_dir: Path,
    title: str,
) -> None:
    color = rank_fraction(errors)
    figure, axis = plt.subplots(figsize=(6.2, 4.8), constrained_layout=True)
    points = axis.scatter(
        validation_embedding[:, 0],
        validation_embedding[:, 1],
        c=color,
        cmap="magma",
        s=9,
        alpha=0.65,
    )
    confirmation = target_masks["confirmation"]
    axis.scatter(
        validation_embedding[confirmation, 0],
        validation_embedding[confirmation, 1],
        facecolors="none",
        edgecolors="cyan",
        s=28,
        linewidths=0.8,
        label="label-free target (confirmation)",
    )
    axis.set_title(title + " latent risk atlas")
    axis.set_xlabel("latent PC1")
    axis.set_ylabel("latent PC2")
    axis.legend(fontsize=8)
    figure.colorbar(points, ax=axis, label="anchor error percentile")
    figure.savefig(combo_dir / "figures" / "latent_risk_atlas.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_synthesis_projection(
    train_embedding: np.ndarray,
    target_train_mask: np.ndarray,
    generic_embedding: np.ndarray,
    targeted_embedding: np.ndarray,
    combo_dir: Path,
    title: str,
) -> None:
    rng = np.random.default_rng(913)
    shown = rng.choice(train_embedding.shape[0], size=min(4000, train_embedding.shape[0]), replace=False)
    figure, axis = plt.subplots(figsize=(6.2, 4.8), constrained_layout=True)
    axis.scatter(train_embedding[shown, 0], train_embedding[shown, 1], c="lightgray", s=6, alpha=0.35)
    target_shown = shown[target_train_mask[shown]]
    axis.scatter(
        train_embedding[target_shown, 0],
        train_embedding[target_shown, 1],
        c="#d55e00",
        s=10,
        alpha=0.65,
        label="novel-transition train",
    )
    axis.scatter(
        generic_embedding[:, 0],
        generic_embedding[:, 1],
        facecolors="none",
        edgecolors="#009e73",
        s=16,
        linewidths=0.55,
        alpha=0.55,
        label="generic RAG",
    )
    axis.scatter(
        targeted_embedding[:, 0],
        targeted_embedding[:, 1],
        facecolors="none",
        edgecolors="#0072b2",
        s=18,
        linewidths=0.65,
        alpha=0.65,
        label="model-conditioned RAG",
    )
    axis.set_title(title + " synthetic latent projection")
    axis.set_xlabel("latent PC1")
    axis.set_ylabel("latent PC2")
    axis.legend(fontsize=8)
    figure.savefig(combo_dir / "figures" / "synthetic_latent_projection.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_results(
    coverage: Mapping[str, Any],
    training: Mapping[str, Any],
    combo_dir: Path,
    title: str,
) -> None:
    labels = ("Base", "Replay", "Generic", "Targeted")
    colors = ("#777777", "#cc79a7", "#009e73", "#0072b2")
    confirmation = coverage["confirmation"]
    coverage_values = [confirmation[group]["target_distance"] for group in GROUPS]
    mae_values = [training["aggregate"][group]["target_mae"]["mean"] for group in GROUPS]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    axes[0].bar(labels, coverage_values, color=colors)
    axes[0].set_title("Oracle target transition gap (lower is better)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(labels, mae_values, color=colors)
    axes[1].set_title("Confirmation target MAE (3-seed mean)")
    axes[1].tick_params(axis="x", rotation=15)
    figure.suptitle(title)
    figure.savefig(combo_dir / "figures" / "coverage_and_forecasting.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def analyze_combination(
    item: Mapping[str, Any],
    config: Mapping[str, Any],
    output_dir: Path,
    stage: str,
    force: bool,
) -> Dict[str, Any]:
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    role = str(item["role"])
    key = f"{dataset_name}::{model_name}"
    combo_dir = output_dir / "combinations" / dataset_name / model_name
    (combo_dir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"\nLoading {key}", flush=True)
    args = _data_args(config["datasets"][dataset_name], config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, _ = collect_windows(validation_data)
    masks = temporal_masks(
        validation_x.shape[0],
        float(config["atlas"]["validation_development_fraction"]),
        int(config["atlas"]["temporal_gap_windows"]),
    )

    anchor_model, anchor_artifacts, anchor_training = train_or_load_anchor(
        dataset_name,
        model_name,
        train_x,
        train_y,
        validation_x,
        config,
        combo_dir,
        force,
    )
    train_representation = anchor_artifacts["train_representation"]
    validation_representation = anchor_artifacts["validation_representation"]
    scaler = StandardScaler().fit(train_representation)
    train_scaled = scaler.transform(train_representation).astype(np.float32)
    validation_scaled = scaler.transform(validation_representation).astype(np.float32)
    dimensions = min(
        int(config["atlas"]["latent_pca_dimensions"]),
        train_scaled.shape[0] - 1,
        train_scaled.shape[1],
    )
    projector = PCA(
        n_components=dimensions,
        whiten=True,
        svd_solver="randomized",
        random_state=int(config["experiment"]["anchor_seed"]),
    )
    train_embedding = projector.fit_transform(train_scaled).astype(np.float32)
    validation_embedding = projector.transform(validation_scaled).astype(np.float32)

    neighbor_count = int(config["atlas"]["causal_neighbor_candidates"])
    train_neighbors, train_neighbor_distances = causal_topk_neighbors(
        train_embedding,
        train_embedding,
        train_starts,
        train_starts,
        window_span=int(config["window"]["seq_len"] + config["window"]["pred_len"]),
        topk=neighbor_count,
        query_chunk_size=int(config["atlas"]["query_chunk_size"]),
    )
    scale_floor = scale_floor_from_train(
        train_x, float(config["atlas"]["transition_scale_floor_quantile"])
    )
    train_transition = normalized_transitions(train_x, train_y, scale_floor)
    validation_transition = normalized_transitions(validation_x, validation_y, scale_floor)
    train_novelty, valid_neighbor_count = train_transition_novelty(
        train_transition,
        train_neighbors,
        int(config["atlas"]["minimum_valid_neighbors"]),
    )
    candidate_has_novel_donor = np.asarray(
        [
            np.any(
                np.isfinite(train_novelty[row[row >= 0]])
            )
            if np.any(row >= 0)
            else False
            for row in train_neighbors
        ],
        dtype=bool,
    )
    eligible = (
        valid_neighbor_count >= int(config["atlas"]["minimum_valid_neighbors"])
    ) & candidate_has_novel_donor & np.isfinite(train_novelty)
    eligible_rows = np.flatnonzero(eligible)
    target_count = max(
        1,
        int(
            np.ceil(
                eligible_rows.size * float(config["atlas"]["target_train_percent"]) / 100.0
            )
        ),
    )
    target_seed_rows = eligible_rows[np.argsort(train_novelty[eligible_rows])[-target_count:]]
    target_train_mask = np.zeros(train_x.shape[0], dtype=bool)
    target_train_mask[target_seed_rows] = True
    target_neighbors, chosen_target_donor = reorder_neighbors_by_novelty(
        train_neighbors, train_novelty, target_seed_rows
    )
    keep = chosen_target_donor >= 0
    target_seed_rows = target_seed_rows[keep]
    chosen_target_donor = chosen_target_donor[keep]
    target_train_mask[:] = False
    target_train_mask[target_seed_rows] = True

    rng = np.random.default_rng(int(config["experiment"]["anchor_seed"]) + 701)
    generic_seed_rows = rng.choice(eligible_rows, size=target_seed_rows.size, replace=False)
    synth_cfg = config["synthesis"]
    target_synth_x, target_synth_y, target_lineage = synthesize_retrieved_transition_graft(
        train_x,
        train_y,
        target_seed_rows,
        target_neighbors,
        splice_fraction=float(synth_cfg["splice_fraction"]),
        blend_steps=int(synth_cfg["blend_steps"]),
        selection=str(synth_cfg["target_neighbor_selection"]),
        scale_ratio_min=float(synth_cfg["scale_ratio_min"]),
        scale_ratio_max=float(synth_cfg["scale_ratio_max"]),
        history_scale_floor_quantile=float(synth_cfg["history_scale_floor_quantile"]),
    )
    generic_synth_x, generic_synth_y, generic_lineage = synthesize_retrieved_transition_graft(
        train_x,
        train_y,
        generic_seed_rows,
        train_neighbors,
        splice_fraction=float(synth_cfg["splice_fraction"]),
        blend_steps=int(synth_cfg["blend_steps"]),
        selection=str(synth_cfg["generic_neighbor_selection"]),
        scale_ratio_min=float(synth_cfg["scale_ratio_min"]),
        scale_ratio_max=float(synth_cfg["scale_ratio_max"]),
        history_scale_floor_quantile=float(synth_cfg["history_scale_floor_quantile"]),
    )

    evaluation_batch = int(config["training"]["eval_batch_size"])
    pool_bins = int(config["atlas"]["representation_pool_bins"])
    _, target_representation = predict_and_represent(
        model_name, anchor_model, target_synth_x, evaluation_batch, pool_bins
    )
    _, generic_representation = predict_and_represent(
        model_name, anchor_model, generic_synth_x, evaluation_batch, pool_bins
    )
    target_embedding = projector.transform(scaler.transform(target_representation)).astype(np.float32)
    generic_embedding = projector.transform(scaler.transform(generic_representation)).astype(np.float32)
    target_transition = normalized_transitions(target_synth_x, target_synth_y, scale_floor)
    generic_transition = normalized_transitions(generic_synth_x, generic_synth_y, scale_floor)

    risk, novelty_demand, latent_distance = validation_risk_score(
        train_embedding,
        validation_embedding,
        train_novelty,
        neighbor_count,
        float(config["atlas"]["risk_distance_weight"]),
    )
    target_masks = {
        segment: top_percent_mask(
            risk, mask, float(config["atlas"]["target_validation_percent"])
        )
        for segment, mask in masks.items()
    }
    anchor_errors = sample_standardized_mae(
        anchor_artifacts["validation_prediction"], validation_y
    )
    discovery = discovery_metrics(
        anchor_errors,
        risk,
        masks,
        target_masks,
        float(config["evaluation"]["hard_percent"]),
    )

    coverage_neighbors = int(config["evaluation"]["coverage_neighbors"])
    base_coverage = conditional_transition_coverage(
        train_embedding,
        train_transition,
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    generic_coverage = conditional_transition_coverage(
        np.concatenate([train_embedding, generic_embedding], axis=0),
        np.concatenate([train_transition, generic_transition], axis=0),
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    targeted_coverage = conditional_transition_coverage(
        np.concatenate([train_embedding, target_embedding], axis=0),
        np.concatenate([train_transition, target_transition], axis=0),
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    coverage_distances = {
        "Base": base_coverage,
        "Transition-Replay": base_coverage.copy(),
        "Generic-Transition-RAG": generic_coverage,
        "Model-Conditioned-Transition-RAG": targeted_coverage,
    }
    coverage = coverage_summary(coverage_distances, masks, target_masks)
    target_synthesis = synthesis_summary(
        train_embedding,
        target_embedding,
        target_train_mask,
        target_transition,
        train_transition,
        coverage_neighbors,
    )
    generic_synthesis = synthesis_summary(
        train_embedding,
        generic_embedding,
        target_train_mask,
        generic_transition,
        train_transition,
        coverage_neighbors,
    )
    target_synthesis.update(
        {
            "seed_transition_novelty_mean": float(np.mean(train_novelty[target_seed_rows])),
            "donor_transition_novelty_mean": float(np.mean(train_novelty[chosen_target_donor])),
            "normalized_history_rms_from_seed_mean": float(
                np.mean(target_lineage["normalized_history_rms_from_seed"])
            ),
            "normalized_future_rms_from_seed_mean": float(
                np.mean(target_lineage["normalized_future_rms_from_seed"])
            ),
        }
    )
    generic_synthesis.update(
        {
            "seed_transition_novelty_mean": float(np.mean(train_novelty[generic_seed_rows])),
            "normalized_history_rms_from_seed_mean": float(
                np.mean(generic_lineage["normalized_history_rms_from_seed"])
            ),
            "normalized_future_rms_from_seed_mean": float(
                np.mean(generic_lineage["normalized_future_rms_from_seed"])
            ),
        }
    )

    np.savez_compressed(
        combo_dir / "atlas_and_synthesis.npz",
        train_embedding=train_embedding,
        validation_embedding=validation_embedding,
        train_transition_novelty=train_novelty,
        train_neighbors=train_neighbors,
        target_seed_rows=target_seed_rows,
        generic_seed_rows=generic_seed_rows,
        target_histories=target_synth_x,
        target_futures=target_synth_y,
        generic_histories=generic_synth_x,
        generic_futures=generic_synth_y,
        target_embedding=target_embedding,
        generic_embedding=generic_embedding,
        risk_score=risk,
        novelty_demand=novelty_demand,
        latent_distance=latent_distance,
        development_mask=masks["development"],
        confirmation_mask=masks["confirmation"],
        development_target=target_masks["development"],
        confirmation_target=target_masks["confirmation"],
        anchor_errors=anchor_errors,
        base_coverage=base_coverage,
        generic_coverage=generic_coverage,
        targeted_coverage=targeted_coverage,
    )
    plot_atlas(validation_embedding, anchor_errors, target_masks, combo_dir, key)
    plot_synthesis_projection(
        train_embedding,
        target_train_mask,
        generic_embedding,
        target_embedding,
        combo_dir,
        key,
    )

    result: Dict[str, Any] = {
        "dataset": dataset_name,
        "model": model_name,
        "role": role,
        "protocol": {
            "train_windows": int(train_x.shape[0]),
            "validation_windows": int(validation_x.shape[0]),
            "channels": int(train_x.shape[2]),
            "target_train_seeds": int(target_seed_rows.size),
            "generic_train_seeds": int(generic_seed_rows.size),
            "latent_dimensions": int(dimensions),
            "latent_explained_variance": float(np.sum(projector.explained_variance_ratio_)),
            "valid_transition_atlas_rows": int(np.count_nonzero(eligible)),
            "validation_labels_used_for_targeting": False,
            "test_accessed": False,
        },
        "discovery": discovery,
        "synthesis": {
            "targeted": target_synthesis,
            "generic": generic_synthesis,
        },
        "coverage": coverage,
    }
    _write_json(combo_dir / "summary.json", result)

    if stage == "all":
        auxiliaries = {
            "Base": None,
            "Transition-Replay": (train_x[target_seed_rows], train_y[target_seed_rows]),
            "Generic-Transition-RAG": (generic_synth_x, generic_synth_y),
            "Model-Conditioned-Transition-RAG": (target_synth_x, target_synth_y),
        }
        run_results: Dict[str, Dict[str, Any]] = {group: {} for group in GROUPS}
        for group in GROUPS:
            for seed in [int(value) for value in config["experiment"]["seeds"]]:
                run_results[group][str(seed)] = run_training_group(
                    group,
                    seed,
                    dataset_name,
                    model_name,
                    train_x,
                    train_y,
                    validation_x,
                    validation_y,
                    masks,
                    target_masks,
                    config,
                    combo_dir,
                    auxiliaries[group],
                    anchor_artifacts,
                    anchor_training,
                    force,
                )
        training = aggregate_training_results(
            run_results,
            combo_dir,
            masks,
            target_masks,
            config,
            coverage,
            discovery,
        )
        result["training_results"] = training
        result["decision"] = {"gate_passed": bool(training["gate"]["passed"])}
        plot_results(coverage, training, combo_dir, key)
    else:
        result["decision"] = {"gate_passed": False, "training_skipped": True}
    _write_json(combo_dir / "summary.json", result)
    del anchor_model, anchor_artifacts
    del train_x, train_y, validation_x, validation_y
    gc.collect()
    return result


def plot_cross_combination(results: Mapping[str, Any], output_dir: Path) -> None:
    trained = {key: value for key, value in results.items() if "training_results" in value}
    if not trained:
        return
    columns = list(trained)
    rows = (
        "confirmation_error_lift",
        "target_coverage_improvement_vs_base_pct",
        "target_coverage_advantage_vs_generic_pct",
        "target_mae_improvement_vs_base_pct",
        "target_mae_improvement_vs_replay_pct",
        "target_mae_improvement_vs_generic_pct",
        "overall_mae_improvement_vs_base_pct",
    )
    values = np.asarray(
        [
            [trained[column]["training_results"]["gate"][row] for column in columns]
            for row in rows
        ],
        dtype=np.float32,
    )
    display = values.copy()
    display[0] = (display[0] - 1.0) * 100.0
    figure, axis = plt.subplots(
        figsize=(4.1 * len(columns), 5.8), constrained_layout=True
    )
    limit = max(1.0, float(np.max(np.abs(display))))
    image = axis.imshow(display, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(
        np.arange(len(columns)), [column.replace("::", "\n") for column in columns]
    )
    axis.set_yticks(np.arange(len(rows)), rows)
    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            axis.text(column, row, f"{display[row, column]:.2f}", ha="center", va="center")
    axis.set_title("MCTR confirmation diagnostics (percentage points; error lift shown above 1.0)")
    figure.colorbar(image, ax=axis)
    figure.savefig(output_dir / "figures" / "cross_combination_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_dir = (
        _project_path(config["output"]["root"])
        / str(config["experiment"]["id"])
        / config_hash
    )
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)

    combinations: Dict[str, Any] = {}
    for item in config["combinations"]:
        key = f"{item['dataset']}::{item['model']}"
        combinations[key] = analyze_combination(
            item, config, output_dir, cli.stage, cli.force
        )

    frozen = [
        key
        for key, value in combinations.items()
        if str(value["role"]).startswith("frozen_")
    ]
    frozen_passed = [
        key
        for key in frozen
        if bool(combinations[key].get("decision", {}).get("gate_passed", False))
    ]
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "artificial_samples_removed": 0,
            "validation_labels_used_for_targeting": False,
            "train_futures_used_for_transition_atlas": True,
            "test_accessed": False,
            "groups": GROUPS,
            "seeds": config["experiment"]["seeds"],
        },
        "combinations": combinations,
        "project_gate": {
            "frozen_confirmation_combinations": frozen,
            "passed_combinations": frozen_passed,
            "required_passes": len(frozen),
            "passed": bool(len(frozen_passed) == len(frozen) and len(frozen) > 0),
        },
    }
    plot_cross_combination(combinations, output_dir)
    _write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
