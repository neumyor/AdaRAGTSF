#!/usr/bin/env python3
"""Risk-targeted RAG using model-consensus donor selection.

The runner enforces three sequential gates: existing-fold donor screening,
synthetic/coverage diagnostics, and only then equal-budget downstream training.
The test split is never constructed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_hard_sample_geometry_study import (
    _data_args,
    predict_and_represent,
    sample_standardized_mae,
    scale_floor_from_train,
)
from tools.run_model_conditioned_transition_rag import (
    _moving_block_bootstrap,
    conditional_transition_coverage,
    discovery_metrics,
    normalized_transitions,
    rank_fraction,
    run_training_group,
    temporal_masks,
    top_percent_mask,
    train_or_load_anchor,
)
from tools.run_time_aware_transition_backtest import (
    calendar_features,
    mc_dropout_predictions,
    time_aware_neighbor_rows,
    timestamp_hours,
    window_forecast_timestamps,
)
from tools.tail_synthesis_utils import collect_windows, synthesize_retrieved_transition_graft


EPS = 1.0e-8
GROUPS = ("Base", "Risk-Replay", "Risk-Latent-RAG", "Risk-Consensus-RAG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run consensus-donor RAG POC")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("screen", "analyze", "all"), default="all")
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


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / max(abs(control), EPS))


def high_risk_rows(risk: np.ndarray, percent: float) -> np.ndarray:
    values = np.asarray(risk, dtype=np.float32)
    count = max(1, int(np.ceil(values.size * float(percent) / 100.0)))
    return np.argsort(values)[-count:].astype(np.int64)


def donor_screen_metrics(
    time_errors: list[np.ndarray],
    consensus_errors: list[np.ndarray],
    rarity_errors: list[np.ndarray],
) -> Dict[str, Any]:
    time_means = np.asarray([np.mean(values) for values in time_errors], dtype=np.float64)
    consensus_means = np.asarray(
        [np.mean(values) for values in consensus_errors], dtype=np.float64
    )
    rarity_means = np.asarray([np.mean(values) for values in rarity_errors], dtype=np.float64)
    return {
        "time_donor_rms": float(np.mean(time_means)),
        "consensus_donor_rms": float(np.mean(consensus_means)),
        "rarity_donor_rms": float(np.mean(rarity_means)),
        "consensus_improvement_vs_time_pct": relative_improvement(
            float(np.mean(time_means)), float(np.mean(consensus_means))
        ),
        "consensus_improvement_vs_rarity_pct": relative_improvement(
            float(np.mean(rarity_means)), float(np.mean(consensus_means))
        ),
        "positive_folds_vs_time": int(np.sum(consensus_means < time_means)),
        "folds": [
            {
                "fold": int(index + 1),
                "samples": int(time_errors[index].size),
                "time_donor_rms": float(time_means[index]),
                "consensus_donor_rms": float(consensus_means[index]),
                "rarity_donor_rms": float(rarity_means[index]),
                "consensus_improvement_vs_time_pct": relative_improvement(
                    float(time_means[index]), float(consensus_means[index])
                ),
            }
            for index in range(len(time_errors))
        ],
    }


def screen_source_backtest(config: Mapping[str, Any], output_dir: Path) -> Dict[str, Any]:
    source_root = _project_path(config["source_backtest"]["root"])
    source_summary = json.loads((source_root / "summary.json").read_text())
    percent = float(config["backtest"]["risk_percent"])
    combinations: Dict[str, Any] = {}
    for key in source_summary["combinations"]:
        dataset_name, model_name = key.split("::")
        fold_root = source_root / "combinations" / dataset_name / model_name / "folds"
        time_errors: list[np.ndarray] = []
        consensus_errors: list[np.ndarray] = []
        rarity_errors: list[np.ndarray] = []
        for fold_index in range(1, 4):
            with np.load(fold_root / str(fold_index) / "diagnostics.npz") as bundle:
                selected = high_risk_rows(bundle["risk"], percent)
                time_errors.append(bundle["latent_time_donor_error"][selected])
                consensus_errors.append(
                    bundle["time_model_consensus_donor_error"][selected]
                )
                rarity_errors.append(bundle["rarity_max_donor_error"][selected])
        combinations[key] = donor_screen_metrics(
            time_errors, consensus_errors, rarity_errors
        )

    gates = config["gates"]["donor_screen"]
    frozen = [str(value) for value in config["source_backtest"]["frozen_combinations"]]
    for key, result in combinations.items():
        checks = {
            "consensus_vs_time": result["consensus_improvement_vs_time_pct"]
            >= float(gates["consensus_improvement_vs_time_min_pct"]),
            "consensus_vs_rarity": result["consensus_improvement_vs_rarity_pct"]
            >= float(gates["consensus_improvement_vs_rarity_min_pct"]),
            "positive_folds": result["positive_folds_vs_time"]
            >= int(gates["positive_folds_vs_time_min"]),
        }
        result["gate"] = {"checks": checks, "passed": bool(all(checks.values()))}
    project_passed = bool(frozen and all(combinations[key]["gate"]["passed"] for key in frozen))
    result = {
        "source": str(source_root),
        "risk_percent": percent,
        "combinations": combinations,
        "frozen_combinations": frozen,
        "passed": project_passed,
        "validation_accessed": False,
        "test_accessed": False,
    }
    _write_json(output_dir / "donor_screen.json", result)
    return result


def collect_development_lineage(
    config: Mapping[str, Any], dataset_name: str, model_name: str
) -> Dict[str, np.ndarray]:
    source_root = _project_path(config["source_backtest"]["root"])
    fold_root = source_root / "combinations" / dataset_name / model_name / "folds"
    values: Dict[str, list[np.ndarray]] = {
        "seed_rows": [],
        "latent_donor_rows": [],
        "consensus_donor_rows": [],
        "fold": [],
    }
    for fold_index in range(1, 4):
        with np.load(fold_root / str(fold_index) / "diagnostics.npz") as bundle:
            selected = high_risk_rows(bundle["risk"], float(config["backtest"]["risk_percent"]))
            count = selected.size
            values["seed_rows"].append(bundle["query_rows"][selected].astype(np.int64))
            values["latent_donor_rows"].append(
                bundle["latent_mean_donor_rows"][selected].astype(np.int64)
            )
            values["consensus_donor_rows"].append(
                bundle["time_model_consensus_donor_rows"][selected].astype(np.int64)
            )
            values["fold"].append(np.full(count, fold_index, dtype=np.int64))
    output = {name: np.concatenate(parts) for name, parts in values.items()}
    if np.unique(output["seed_rows"]).size != output["seed_rows"].size:
        raise RuntimeError("Rolling development seed blocks unexpectedly overlap")
    return output


def single_donor_neighbors(
    corpus_size: int, seed_rows: np.ndarray, donor_rows: np.ndarray
) -> np.ndarray:
    seeds = np.asarray(seed_rows, dtype=np.int64)
    donors = np.asarray(donor_rows, dtype=np.int64)
    if seeds.shape != donors.shape:
        raise ValueError("Seed and donor rows must align")
    if np.any(donors >= seeds):
        raise ValueError("Every donor must be strictly earlier than its seed")
    neighbors = np.full((int(corpus_size), 1), -1, dtype=np.int64)
    neighbors[seeds, 0] = donors
    return neighbors


def synthesize_from_lineage(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    donor_rows: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    synth = config["synthesis"]
    neighbors = single_donor_neighbors(train_x.shape[0], seed_rows, donor_rows)
    return synthesize_retrieved_transition_graft(
        train_x,
        train_y,
        seed_rows,
        neighbors,
        splice_fraction=float(synth["splice_fraction"]),
        blend_steps=int(synth["blend_steps"]),
        selection="nearest_history",
        scale_ratio_min=float(synth["scale_ratio_min"]),
        scale_ratio_max=float(synth["scale_ratio_max"]),
        history_scale_floor_quantile=float(synth["history_scale_floor_quantile"]),
    )


def validation_risk(
    model: torch.nn.Module,
    train_embedding: np.ndarray,
    validation_embedding: np.ndarray,
    train_transition: np.ndarray,
    train_timestamps,
    validation_timestamps,
    validation_x: np.ndarray,
    scale_floor: np.ndarray,
    config: Mapping[str, Any],
    mc_seed: int,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    train_calendar = calendar_features(train_timestamps)
    validation_calendar = calendar_features(validation_timestamps)
    train_hours = timestamp_hours(train_timestamps)
    validation_hours = timestamp_hours(validation_timestamps)
    _, time_rows, latent_distances, _ = time_aware_neighbor_rows(
        train_embedding,
        validation_embedding,
        train_calendar,
        validation_calendar,
        train_hours,
        validation_hours,
        int(config["atlas"]["latent_candidates"]),
        int(config["atlas"]["selected_neighbors"]),
        float(config["backtest"]["calendar_weight"]),
        float(config["backtest"]["recency_weight"]),
    )
    time_transition = train_transition[time_rows]
    dispersion = np.sqrt(
        np.mean(
            (time_transition - time_transition.mean(axis=1, keepdims=True)) ** 2,
            axis=(1, 2),
        )
    )
    _, mc_std = mc_dropout_predictions(
        model,
        validation_x,
        int(config["backtest"]["mc_dropout_passes"]),
        int(config["training"]["eval_batch_size"]),
        seed=int(mc_seed),
    )
    query_scale = np.maximum(validation_x.std(axis=1), scale_floor[None, :])
    uncertainty = np.mean(mc_std / query_scale[:, None, :], axis=(1, 2))
    selected = min(int(config["atlas"]["selected_neighbors"]), latent_distances.shape[1])
    latent_distance = latent_distances[:, :selected].mean(axis=1)
    risk = (
        np.maximum(rank_fraction(latent_distance), EPS)
        * np.maximum(rank_fraction(dispersion), EPS)
        * np.maximum(rank_fraction(uncertainty), EPS)
    ) ** (1.0 / 3.0)
    return risk.astype(np.float32), {
        "latent_distance": latent_distance.astype(np.float32),
        "time_dispersion": dispersion.astype(np.float32),
        "uncertainty": uncertainty.astype(np.float32),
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
            group: relative_improvement(base, output[segment][group]["target_distance"])
            for group in distances
        }
    return output


def analyze_synthesis(
    item: Mapping[str, Any],
    config: Mapping[str, Any],
    output_dir: Path,
    donor_screen: Mapping[str, Any],
    force: bool,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    key = f"{dataset_name}::{model_name}"
    combo_dir = output_dir / "combinations" / dataset_name / model_name
    (combo_dir / "figures").mkdir(parents=True, exist_ok=True)
    args = _data_args(config["datasets"][dataset_name], config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, validation_starts = collect_windows(validation_data)
    lineage = collect_development_lineage(config, dataset_name, model_name)
    latent_x, latent_y, latent_meta = synthesize_from_lineage(
        train_x,
        train_y,
        lineage["seed_rows"],
        lineage["latent_donor_rows"],
        config,
    )
    consensus_x, consensus_y, consensus_meta = synthesize_from_lineage(
        train_x,
        train_y,
        lineage["seed_rows"],
        lineage["consensus_donor_rows"],
        config,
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
    scaler = StandardScaler().fit(anchor_artifacts["train_representation"])
    train_scaled = scaler.transform(anchor_artifacts["train_representation"]).astype(np.float32)
    validation_scaled = scaler.transform(anchor_artifacts["validation_representation"]).astype(
        np.float32
    )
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
    batch = int(config["training"]["eval_batch_size"])
    bins = int(config["atlas"]["representation_pool_bins"])
    _, latent_representation = predict_and_represent(
        model_name, anchor_model, latent_x, batch, bins
    )
    _, consensus_representation = predict_and_represent(
        model_name, anchor_model, consensus_x, batch, bins
    )
    latent_embedding = projector.transform(scaler.transform(latent_representation)).astype(
        np.float32
    )
    consensus_embedding = projector.transform(
        scaler.transform(consensus_representation)
    ).astype(np.float32)

    scale_floor = scale_floor_from_train(
        train_x, float(config["atlas"]["transition_scale_floor_quantile"])
    )
    train_transition = normalized_transitions(train_x, train_y, scale_floor)
    validation_transition = normalized_transitions(validation_x, validation_y, scale_floor)
    latent_transition = normalized_transitions(latent_x, latent_y, scale_floor)
    consensus_transition = normalized_transitions(consensus_x, consensus_y, scale_floor)
    seed_transition = train_transition[lineage["seed_rows"]]
    latent_query_error = np.sqrt(
        np.mean((latent_transition - seed_transition) ** 2, axis=1)
    )
    consensus_query_error = np.sqrt(
        np.mean((consensus_transition - seed_transition) ** 2, axis=1)
    )

    nearest = NearestNeighbors(n_neighbors=1).fit(train_embedding)
    latent_manifold = nearest.kneighbors(latent_embedding, return_distance=True)[0][:, 0]
    consensus_manifold = nearest.kneighbors(consensus_embedding, return_distance=True)[0][:, 0]
    latent_unique = np.unique(lineage["latent_donor_rows"]).size / lineage["seed_rows"].size
    consensus_unique = (
        np.unique(lineage["consensus_donor_rows"]).size / lineage["seed_rows"].size
    )

    train_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name], train_starts, int(config["window"]["seq_len"])
    )
    validation_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name],
        validation_starts,
        int(config["window"]["seq_len"]),
    )
    risk, risk_components = validation_risk(
        anchor_model,
        train_embedding,
        validation_embedding,
        train_transition,
        train_timestamps,
        validation_timestamps,
        validation_x,
        scale_floor,
        config,
        int(config["experiment"]["anchor_seed"])
        + sum(ord(character) for character in dataset_name + model_name)
        + 9000,
    )
    masks = temporal_masks(
        validation_x.shape[0],
        float(config["atlas"]["validation_development_fraction"]),
        int(config["atlas"]["temporal_gap_windows"]),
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
    coverage_neighbors = int(config["atlas"]["coverage_neighbors"])
    base_coverage = conditional_transition_coverage(
        train_embedding,
        train_transition,
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    latent_coverage = conditional_transition_coverage(
        np.concatenate([train_embedding, latent_embedding], axis=0),
        np.concatenate([train_transition, latent_transition], axis=0),
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    consensus_coverage = conditional_transition_coverage(
        np.concatenate([train_embedding, consensus_embedding], axis=0),
        np.concatenate([train_transition, consensus_transition], axis=0),
        validation_embedding,
        validation_transition,
        coverage_neighbors,
    )
    coverage = coverage_summary(
        {
            "Base": base_coverage,
            "Risk-Replay": base_coverage.copy(),
            "Risk-Latent-RAG": latent_coverage,
            "Risk-Consensus-RAG": consensus_coverage,
        },
        masks,
        target_masks,
    )

    confirmation = coverage["confirmation"]
    consensus_gain = confirmation["target_improvement_vs_base_pct"][
        "Risk-Consensus-RAG"
    ]
    latent_gain = confirmation["target_improvement_vs_base_pct"]["Risk-Latent-RAG"]
    query_gain = relative_improvement(
        float(np.mean(latent_query_error)), float(np.mean(consensus_query_error))
    )
    manifold_ratio = float(
        np.mean(consensus_manifold) / max(float(np.mean(latent_manifold)), EPS)
    )
    diversity_ratio = float(consensus_unique / max(latent_unique, EPS))
    gates = config["gates"]["synthesis"]
    checks = {
        "source_donor_screen": bool(donor_screen["passed"]),
        "query_coverage": query_gain
        >= float(gates["query_coverage_improvement_vs_latent_min_pct"]),
        "validation_coverage_vs_base": consensus_gain
        > float(gates["validation_coverage_improvement_vs_base_min_pct"]),
        "validation_coverage_vs_latent": consensus_gain - latent_gain
        > float(gates["validation_coverage_advantage_vs_latent_min_pct"]),
        "manifold_distance": manifold_ratio
        <= float(gates["manifold_distance_ratio_vs_latent_max"]),
        "donor_diversity": diversity_ratio
        >= float(gates["donor_unique_fraction_ratio_vs_latent_min"]),
        "confirmation_error_lift": discovery["confirmation"]["error_lift"]
        >= float(gates["confirmation_error_lift_min"]),
        "confirmation_hard_enrichment": discovery["confirmation"]["hard_enrichment"]
        >= float(gates["confirmation_hard_enrichment_min"]),
    }
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "role": str(item["role"]),
        "protocol": {
            "train_windows": int(train_x.shape[0]),
            "validation_windows": int(validation_x.shape[0]),
            "synthetic_samples_per_rag_group": int(lineage["seed_rows"].size),
            "validation_labels_used_for_targeting": False,
            "test_accessed": False,
        },
        "donor_screen": donor_screen["combinations"][key],
        "query_coverage": {
            "latent_rms": float(np.mean(latent_query_error)),
            "consensus_rms": float(np.mean(consensus_query_error)),
            "consensus_improvement_vs_latent_pct": query_gain,
        },
        "synthesis": {
            "latent": {
                "nearest_train_latent_distance_mean": float(np.mean(latent_manifold)),
                "unique_donor_fraction": float(latent_unique),
                "splice_step_ratio_p95": float(np.quantile(latent_meta["splice_step_ratio"], 0.95)),
            },
            "consensus": {
                "nearest_train_latent_distance_mean": float(np.mean(consensus_manifold)),
                "unique_donor_fraction": float(consensus_unique),
                "splice_step_ratio_p95": float(
                    np.quantile(consensus_meta["splice_step_ratio"], 0.95)
                ),
            },
            "manifold_distance_ratio_vs_latent": manifold_ratio,
            "donor_unique_fraction_ratio_vs_latent": diversity_ratio,
        },
        "discovery": discovery,
        "coverage": coverage,
        "gate": {
            "checks": checks,
            "passed_checks": int(sum(checks.values())),
            "required_checks": int(len(checks)),
            "passed": bool(all(checks.values())),
        },
    }
    np.savez_compressed(
        combo_dir / "atlas_and_synthesis.npz",
        seed_rows=lineage["seed_rows"],
        latent_donor_rows=lineage["latent_donor_rows"],
        consensus_donor_rows=lineage["consensus_donor_rows"],
        latent_histories=latent_x,
        latent_futures=latent_y,
        consensus_histories=consensus_x,
        consensus_futures=consensus_y,
        train_embedding=train_embedding,
        validation_embedding=validation_embedding,
        latent_embedding=latent_embedding,
        consensus_embedding=consensus_embedding,
        risk=risk,
        anchor_errors=anchor_errors,
        development_mask=masks["development"],
        confirmation_mask=masks["confirmation"],
        development_target=target_masks["development"],
        confirmation_target=target_masks["confirmation"],
        base_coverage=base_coverage,
        latent_coverage=latent_coverage,
        consensus_coverage=consensus_coverage,
        **risk_components,
    )
    plot_analysis(
        train_embedding,
        validation_embedding,
        latent_embedding,
        consensus_embedding,
        anchor_errors,
        target_masks["confirmation"],
        confirmation,
        combo_dir,
        key,
    )
    _write_json(combo_dir / "analysis.json", result)
    context = {
        "train_x": train_x,
        "train_y": train_y,
        "validation_x": validation_x,
        "validation_y": validation_y,
        "masks": masks,
        "target_masks": target_masks,
        "lineage": lineage,
        "latent_x": latent_x,
        "latent_y": latent_y,
        "consensus_x": consensus_x,
        "consensus_y": consensus_y,
        "anchor_artifacts": anchor_artifacts,
        "anchor_training": anchor_training,
        "anchor_model": anchor_model,
        "combo_dir": combo_dir,
    }
    return result, context


def plot_analysis(
    train_embedding: np.ndarray,
    validation_embedding: np.ndarray,
    latent_embedding: np.ndarray,
    consensus_embedding: np.ndarray,
    anchor_errors: np.ndarray,
    confirmation_target: np.ndarray,
    confirmation_coverage: Mapping[str, Any],
    combo_dir: Path,
    title: str,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.3, 4.3), constrained_layout=True)
    points = axes[0].scatter(
        validation_embedding[:, 0],
        validation_embedding[:, 1],
        c=rank_fraction(anchor_errors),
        cmap="magma",
        s=8,
        alpha=0.55,
    )
    axes[0].scatter(
        validation_embedding[confirmation_target, 0],
        validation_embedding[confirmation_target, 1],
        facecolors="none",
        edgecolors="cyan",
        s=25,
        linewidths=0.7,
        label="confirmation risk top-20%",
    )
    axes[0].set_title("Validation latent risk atlas")
    axes[0].legend(fontsize=7)
    figure.colorbar(points, ax=axes[0], label="anchor error percentile")
    rng = np.random.default_rng(2026)
    shown = rng.choice(train_embedding.shape[0], min(3000, train_embedding.shape[0]), False)
    axes[1].scatter(
        train_embedding[shown, 0], train_embedding[shown, 1], c="lightgray", s=5, alpha=0.3
    )
    axes[1].scatter(
        latent_embedding[:, 0], latent_embedding[:, 1], facecolors="none", edgecolors="#009e73", s=14, alpha=0.5, label="Latent-RAG"
    )
    axes[1].scatter(
        consensus_embedding[:, 0], consensus_embedding[:, 1], facecolors="none", edgecolors="#0072b2", s=14, alpha=0.5, label="Consensus-RAG"
    )
    axes[1].set_title("Synthetic projection")
    axes[1].legend(fontsize=7)
    labels = list(GROUPS)
    values = [confirmation_coverage[group]["target_distance"] for group in labels]
    axes[2].bar(labels, values, color=("#777777", "#cc79a7", "#009e73", "#0072b2"))
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_title("Confirmation target coverage\n(lower is better)")
    figure.suptitle(title + " consensus-donor synthesis gate")
    figure.savefig(combo_dir / "figures" / "synthesis_gate.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def aggregate_training(
    run_results: Mapping[str, Mapping[str, Any]],
    context: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    seeds = [str(value) for value in config["experiment"]["seeds"]]
    aggregate: Dict[str, Any] = {}
    mean_errors: Dict[str, np.ndarray] = {}
    for group in GROUPS:
        errors = [
            np.load(
                context["combo_dir"] / "runs" / group / seed / "predictions.npz",
                allow_pickle=False,
            )["sample_mae"]
            for seed in seeds
        ]
        mean_errors[group] = np.mean(np.stack(errors), axis=0)
        aggregate[group] = {}
        for metric in ("overall_mae", "target_mae", "head_mae"):
            values = np.asarray(
                [
                    run_results[group][seed]["metrics"]["confirmation"][metric]
                    for seed in seeds
                ],
                dtype=np.float64,
            )
            aggregate[group][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "by_seed": {seed: float(value) for seed, value in zip(seeds, values)},
            }
    target = "Risk-Consensus-RAG"
    comparisons = {
        control: {
            metric: relative_improvement(
                aggregate[control][metric]["mean"], aggregate[target][metric]["mean"]
            )
            for metric in ("overall_mae", "target_mae", "head_mae")
        }
        for control in ("Base", "Risk-Replay", "Risk-Latent-RAG")
    }
    confirmation_target = context["target_masks"]["confirmation"]
    for control in comparisons:
        comparisons[control]["target_block_bootstrap"] = _moving_block_bootstrap(
            mean_errors[control],
            mean_errors[target],
            confirmation_target,
            int(config["evaluation"]["bootstrap_block_length"]),
            int(config["evaluation"]["bootstrap_replicates"]),
            52000 + sum(ord(char) for char in control),
        )
    positive = sum(
        aggregate[target]["target_mae"]["by_seed"][seed]
        < aggregate["Base"]["target_mae"]["by_seed"][seed]
        for seed in seeds
    )
    gates = config["gates"]["downstream"]
    checks = {
        "target_vs_base": comparisons["Base"]["target_mae"]
        >= float(gates["target_mae_improvement_vs_base_min_pct"]),
        "overall_vs_base": comparisons["Base"]["overall_mae"]
        >= float(gates["overall_mae_improvement_vs_base_min_pct"]),
        "target_vs_replay": comparisons["Risk-Replay"]["target_mae"]
        > float(gates["target_mae_improvement_vs_replay_min_pct"]),
        "target_vs_latent": comparisons["Risk-Latent-RAG"]["target_mae"]
        > float(gates["target_mae_improvement_vs_latent_min_pct"]),
        "positive_seeds": positive >= int(gates["positive_seeds_vs_base_min"]),
        "head_degradation": -comparisons["Base"]["head_mae"]
        <= float(gates["head_degradation_vs_base_max_pct"]),
    }
    return {
        "aggregate": aggregate,
        "comparisons": comparisons,
        "positive_seeds_vs_base": int(positive),
        "gate": {
            "checks": checks,
            "passed_checks": int(sum(checks.values())),
            "required_checks": int(len(checks)),
            "passed": bool(all(checks.values())),
        },
    }


def run_downstream(
    item: Mapping[str, Any],
    context: Mapping[str, Any],
    config: Mapping[str, Any],
    force: bool,
) -> Dict[str, Any]:
    auxiliaries = {
        "Base": None,
        "Risk-Replay": (
            context["train_x"][context["lineage"]["seed_rows"]],
            context["train_y"][context["lineage"]["seed_rows"]],
        ),
        "Risk-Latent-RAG": (context["latent_x"], context["latent_y"]),
        "Risk-Consensus-RAG": (context["consensus_x"], context["consensus_y"]),
    }
    run_results: Dict[str, Dict[str, Any]] = {group: {} for group in GROUPS}
    for group in GROUPS:
        for seed in [int(value) for value in config["experiment"]["seeds"]]:
            run_results[group][str(seed)] = run_training_group(
                group,
                seed,
                str(item["dataset"]),
                str(item["model"]),
                context["train_x"],
                context["train_y"],
                context["validation_x"],
                context["validation_y"],
                context["masks"],
                context["target_masks"],
                config,
                context["combo_dir"],
                auxiliaries[group],
                context["anchor_artifacts"],
                context["anchor_training"],
                force,
            )
    result = aggregate_training(run_results, context, config)
    _write_json(context["combo_dir"] / "training.json", result)
    plot_training(result, context["combo_dir"], f"{item['dataset']}::{item['model']}")
    return result


def plot_training(result: Mapping[str, Any], combo_dir: Path, title: str) -> None:
    labels = list(GROUPS)
    overall = [result["aggregate"][group]["overall_mae"]["mean"] for group in labels]
    target = [result["aggregate"][group]["target_mae"]["mean"] for group in labels]
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    colors = ("#777777", "#cc79a7", "#009e73", "#0072b2")
    axes[0].bar(labels, overall, color=colors)
    axes[0].set_title("Confirmation overall MAE")
    axes[1].bar(labels, target, color=colors)
    axes[1].set_title("Confirmation risk-target MAE")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
    figure.suptitle(title + " downstream training")
    figure.savefig(combo_dir / "figures" / "downstream_training.png", dpi=180, bbox_inches="tight")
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
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)
    donor_screen = screen_source_backtest(config, output_dir)
    summary: Dict[str, Any] = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "artificial_samples_removed": 0,
            "validation_labels_used_for_targeting": False,
            "test_accessed": False,
            "groups": GROUPS,
            "sequential_gates": True,
        },
        "donor_screen": donor_screen,
        "combinations": {},
    }
    if not donor_screen["passed"] or cli.stage == "screen":
        summary["decision"] = {
            "stopped_after": "donor_screen",
            "passed": bool(donor_screen["passed"]),
        }
        _write_json(output_dir / "summary.json", summary)
        print(f"Summary: {output_dir / 'summary.json'}", flush=True)
        return

    for item in config["combinations"]:
        key = f"{item['dataset']}::{item['model']}"
        print(f"\nAnalyzing {key}", flush=True)
        analysis, context = analyze_synthesis(
            item, config, output_dir, donor_screen, cli.force
        )
        combo_result: Dict[str, Any] = {"analysis": analysis}
        if cli.stage == "all" and analysis["gate"]["passed"]:
            combo_result["training"] = run_downstream(
                item, context, config, cli.force
            )
        else:
            combo_result["training"] = {
                "skipped": True,
                "reason": "analysis stage only"
                if cli.stage == "analyze"
                else "synthesis gate failed",
            }
        summary["combinations"][key] = combo_result
        del context["anchor_model"]
        gc.collect()
    synthesis_pass = all(
        value["analysis"]["gate"]["passed"] for value in summary["combinations"].values()
    )
    downstream_ran_combinations = [
        key
        for key, value in summary["combinations"].items()
        if not bool(value["training"].get("skipped", False))
    ]
    downstream_ran = bool(downstream_ran_combinations)
    downstream_pass = bool(summary["combinations"]) and all(
        (not bool(value["training"].get("skipped", False)))
        and bool(value["training"]["gate"]["passed"])
        for value in summary["combinations"].values()
    )
    all_frozen = bool(summary["combinations"]) and all(
        str(item["role"]).startswith("frozen_") for item in config["combinations"]
    )
    summary["decision"] = {
        "donor_screen_passed": bool(donor_screen["passed"]),
        "synthesis_gate_passed": bool(synthesis_pass),
        "downstream_ran": bool(downstream_ran),
        "downstream_ran_combinations": downstream_ran_combinations,
        "downstream_gate_passed": bool(downstream_pass),
        "status": (
            "FROZEN-CONFIRMATION-PASS"
            if downstream_pass and all_frozen
            else (
                "DEVELOPMENT-PASS-AWAITING-FROZEN-CONFIRMATION"
                if downstream_pass
                else (
                    "ANALYSIS-PASS-NOT-TRAINED"
                    if synthesis_pass and cli.stage == "analyze"
                    else "NO-GO"
                )
            )
        ),
        "test_accessed": False,
    }
    _write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)
    print(f"Decision: {summary['decision']['status']}", flush=True)


if __name__ == "__main__":
    main()
