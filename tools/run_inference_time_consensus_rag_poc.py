#!/usr/bin/env python3
"""Query-conditioned inference-time RAG with a frozen forecasting model."""
from __future__ import annotations

import argparse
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
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_hard_sample_geometry_study import (
    _data_args,
    build_model,
    sample_standardized_mae,
    scale_floor_from_train,
)
from tools.run_model_conditioned_transition_rag import (
    discovery_metrics,
    normalized_transitions,
    rank_fraction,
    temporal_masks,
    top_percent_mask,
)
from tools.run_time_aware_transition_backtest import (
    calendar_features,
    mc_dropout_predictions,
    time_aware_neighbor_rows,
    timestamp_hours,
    window_forecast_timestamps,
)
from tools.tail_synthesis_utils import collect_windows


EPS = 1.0e-8
METHODS = ("Latent-RAG", "Time-RAG", "Query-Consensus-RAG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference-time consensus RAG POC")
    parser.add_argument("--config", required=True, type=Path)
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


def load_anchor(
    item: Mapping[str, Any], channels: int, config: Mapping[str, Any]
) -> tuple[torch.nn.Module, Dict[str, np.ndarray], Dict[str, Any]]:
    anchor_root = _project_path(item["anchor_root"])
    required = (
        anchor_root / "checkpoint.pth",
        anchor_root / "artifacts.npz",
        anchor_root / "training.json",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing frozen anchor artifacts: {missing}")
    model = build_model(str(item["model"]), channels, config)
    model.load_state_dict(torch.load(required[0], map_location="cpu", weights_only=True))
    with np.load(required[1], allow_pickle=False) as bundle:
        artifacts = {name: np.asarray(bundle[name], dtype=np.float32) for name in bundle.files}
    training = json.loads(required[2].read_text())
    return model.eval(), artifacts, training


def aligned_retrieval_forecast(
    query_x: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    donor_rows: np.ndarray,
    scale_floor: np.ndarray,
    scale_ratio_min: float,
    scale_ratio_max: float,
    chunk_size: int,
) -> np.ndarray:
    """Align donor futures to query level/scale using histories only."""

    rows = np.asarray(donor_rows, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[0] != query_x.shape[0]:
        raise ValueError("donor_rows must be shaped (queries, donors)")
    output = np.empty((query_x.shape[0], train_y.shape[1], train_y.shape[2]), np.float32)
    for start in range(0, query_x.shape[0], int(chunk_size)):
        end = min(query_x.shape[0], start + int(chunk_size))
        query = query_x[start:end]
        selected = rows[start:end]
        donor_x = train_x[selected]
        donor_y = train_y[selected]
        query_scale = np.maximum(query.std(axis=1), scale_floor[None, :])
        donor_scale = np.maximum(donor_x.std(axis=2), scale_floor[None, None, :])
        ratio = np.clip(
            query_scale[:, None, :] / donor_scale,
            float(scale_ratio_min),
            float(scale_ratio_max),
        )
        aligned = query[:, -1:, None, :] + (
            donor_y - donor_x[:, :, -1:, :]
        ) * ratio[:, :, None, :]
        output[start:end] = aligned.mean(axis=1)
    return output


def consensus_donor_rows(
    candidates: np.ndarray,
    train_transition: np.ndarray,
    prototype: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    rows = np.asarray(candidates, dtype=np.int64)
    output = np.empty((rows.shape[0], 1), dtype=np.int64)
    for start in range(0, rows.shape[0], int(chunk_size)):
        end = min(rows.shape[0], start + int(chunk_size))
        candidate_transition = train_transition[rows[start:end]]
        distance = np.sqrt(
            np.mean(
                (candidate_transition - prototype[start:end, None, :]) ** 2,
                axis=2,
            )
        )
        position = np.argmin(distance, axis=1)
        output[start:end, 0] = rows[start:end][np.arange(end - start), position]
    return output


def risk_and_retrieval_predictions(
    dataset_name: str,
    model_name: str,
    model: torch.nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    train_embedding: np.ndarray,
    validation_embedding: np.ndarray,
    train_timestamps,
    validation_timestamps,
    scale_floor: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    retrieval = config["retrieval"]
    latent_candidates, time_rows, latent_distances, _ = time_aware_neighbor_rows(
        train_embedding,
        validation_embedding,
        calendar_features(train_timestamps),
        calendar_features(validation_timestamps),
        timestamp_hours(train_timestamps),
        timestamp_hours(validation_timestamps),
        int(retrieval["latent_candidates"]),
        int(retrieval["selected_neighbors"]),
        float(retrieval["calendar_weight"]),
        float(retrieval["recency_weight"]),
    )
    selected = min(int(retrieval["selected_neighbors"]), latent_candidates.shape[1])
    latent_rows = latent_candidates[:, :selected]
    mc_seed = (
        int(config["experiment"]["seed"])
        + 12000
        + sum(ord(character) for character in dataset_name + model_name)
    )
    mc_mean, mc_std = mc_dropout_predictions(
        model,
        validation_x,
        int(retrieval["mc_dropout_passes"]),
        int(config["training"]["eval_batch_size"]),
        seed=mc_seed,
    )
    train_transition = normalized_transitions(train_x, train_y, scale_floor)
    time_transition = train_transition[time_rows]
    time_prototype = time_transition.mean(axis=1)
    model_transition = normalized_transitions(validation_x, mc_mean, scale_floor)
    weight = float(retrieval["model_consensus_weight"])
    prototype = ((1.0 - weight) * time_prototype + weight * model_transition).astype(
        np.float32
    )
    consensus_rows = consensus_donor_rows(
        latent_candidates,
        train_transition,
        prototype,
        int(retrieval["query_chunk_size"]),
    )
    align_kwargs = {
        "scale_floor": scale_floor,
        "scale_ratio_min": float(retrieval["scale_ratio_min"]),
        "scale_ratio_max": float(retrieval["scale_ratio_max"]),
        "chunk_size": int(retrieval["query_chunk_size"]),
    }
    predictions = {
        "Latent-RAG": aligned_retrieval_forecast(
            validation_x, train_x, train_y, latent_rows, **align_kwargs
        ),
        "Time-RAG": aligned_retrieval_forecast(
            validation_x, train_x, train_y, time_rows, **align_kwargs
        ),
        "Query-Consensus-RAG": aligned_retrieval_forecast(
            validation_x, train_x, train_y, consensus_rows, **align_kwargs
        ),
    }
    time_dispersion = np.sqrt(
        np.mean(
            (time_transition - time_transition.mean(axis=1, keepdims=True)) ** 2,
            axis=(1, 2),
        )
    )
    query_scale = np.maximum(validation_x.std(axis=1), scale_floor[None, :])
    uncertainty = np.mean(mc_std / query_scale[:, None, :], axis=(1, 2))
    latent_distance = latent_distances[:, :selected].mean(axis=1)
    risk = (
        np.maximum(rank_fraction(latent_distance), EPS)
        * np.maximum(rank_fraction(time_dispersion), EPS)
        * np.maximum(rank_fraction(uncertainty), EPS)
    ) ** (1.0 / 3.0)
    diagnostics = {
        "latent_distance": latent_distance.astype(np.float32),
        "time_dispersion": time_dispersion.astype(np.float32),
        "uncertainty": uncertainty.astype(np.float32),
        "consensus_donor_rows": consensus_rows[:, 0],
    }
    return risk.astype(np.float32), predictions, diagnostics


def blended_prediction(
    base: np.ndarray, retrieved: np.ndarray, target_mask: np.ndarray, alpha: float
) -> np.ndarray:
    output = np.asarray(base, dtype=np.float32).copy()
    mask = np.asarray(target_mask, dtype=bool)
    output[mask] = output[mask] + float(alpha) * (retrieved[mask] - output[mask])
    return output


def segment_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    segment_mask: np.ndarray,
    target_mask: np.ndarray,
) -> Dict[str, float | int]:
    errors = sample_standardized_mae(prediction, target)
    head = np.asarray(segment_mask, dtype=bool) & ~np.asarray(target_mask, dtype=bool)
    return {
        "overall_mae": float(np.mean(errors[segment_mask])),
        "target_mae": float(np.mean(errors[target_mask])),
        "head_mae": float(np.mean(errors[head])),
        "overall_count": int(np.count_nonzero(segment_mask)),
        "target_count": int(np.count_nonzero(target_mask)),
    }


def select_alphas(
    base_prediction: np.ndarray,
    retrieved_predictions: Mapping[str, np.ndarray],
    validation_y: np.ndarray,
    development_mask: np.ndarray,
    development_target: np.ndarray,
    alpha_grid: list[float],
) -> tuple[Dict[str, float], Dict[str, Any]]:
    selected: Dict[str, float] = {}
    curves: Dict[str, Any] = {}
    for method in METHODS:
        points = []
        for alpha in sorted(float(value) for value in alpha_grid):
            prediction = blended_prediction(
                base_prediction, retrieved_predictions[method], development_target, alpha
            )
            metrics = segment_metrics(
                prediction, validation_y, development_mask, development_target
            )
            points.append({"alpha": alpha, **metrics})
        best = min(points, key=lambda item: (item["target_mae"], item["alpha"]))
        selected[method] = float(best["alpha"])
        curves[method] = points
    return selected, curves


def prepare_combination(
    item: Mapping[str, Any], config: Mapping[str, Any], output_dir: Path
) -> Dict[str, Any]:
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    args = _data_args(config["datasets"][dataset_name], config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, validation_starts = collect_windows(validation_data)
    model, artifacts, anchor_training = load_anchor(item, train_x.shape[2], config)
    scaler = StandardScaler().fit(artifacts["train_representation"])
    train_scaled = scaler.transform(artifacts["train_representation"]).astype(np.float32)
    validation_scaled = scaler.transform(artifacts["validation_representation"]).astype(
        np.float32
    )
    dimensions = min(
        int(config["retrieval"]["latent_pca_dimensions"]),
        train_scaled.shape[0] - 1,
        train_scaled.shape[1],
    )
    projector = PCA(
        n_components=dimensions,
        whiten=True,
        svd_solver="randomized",
        random_state=int(config["experiment"]["seed"]),
    )
    train_embedding = projector.fit_transform(train_scaled).astype(np.float32)
    validation_embedding = projector.transform(validation_scaled).astype(np.float32)
    scale_floor = scale_floor_from_train(
        train_x, float(config["retrieval"]["transition_scale_floor_quantile"])
    )
    train_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name], train_starts, int(config["window"]["seq_len"])
    )
    validation_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name],
        validation_starts,
        int(config["window"]["seq_len"]),
    )
    risk, retrieved, diagnostics = risk_and_retrieval_predictions(
        dataset_name,
        model_name,
        model,
        train_x,
        train_y,
        validation_x,
        train_embedding,
        validation_embedding,
        train_timestamps,
        validation_timestamps,
        scale_floor,
        config,
    )
    masks = temporal_masks(
        validation_x.shape[0],
        float(config["retrieval"]["validation_development_fraction"]),
        int(config["retrieval"]["temporal_gap_windows"]),
    )
    target_masks = {
        segment: top_percent_mask(
            risk, mask, float(config["retrieval"]["risk_percent"])
        )
        for segment, mask in masks.items()
    }
    base_prediction = np.asarray(artifacts["validation_prediction"], dtype=np.float32)
    base_errors = sample_standardized_mae(base_prediction, validation_y)
    discovery = discovery_metrics(
        base_errors,
        risk,
        masks,
        target_masks,
        float(config["retrieval"]["risk_percent"]),
    )
    combo_dir = output_dir / "combinations" / dataset_name / model_name
    combo_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        combo_dir / "retrieval_predictions.npz",
        base=base_prediction,
        latent=retrieved["Latent-RAG"],
        time=retrieved["Time-RAG"],
        consensus=retrieved["Query-Consensus-RAG"],
        target=validation_y,
        risk=risk,
        development_mask=masks["development"],
        confirmation_mask=masks["confirmation"],
        development_target=target_masks["development"],
        confirmation_target=target_masks["confirmation"],
        **diagnostics,
    )
    del model
    return {
        "dataset": dataset_name,
        "model": model_name,
        "role": str(item["role"]),
        "base_prediction": base_prediction,
        "retrieved": retrieved,
        "validation_y": validation_y,
        "masks": masks,
        "target_masks": target_masks,
        "discovery": discovery,
        "anchor_training": anchor_training,
        "latent_dimensions": int(dimensions),
        "latent_explained_variance": float(np.sum(projector.explained_variance_ratio_)),
        "combo_dir": combo_dir,
    }


def evaluate_combination(
    context: Mapping[str, Any],
    selected_alphas: Mapping[str, float],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    methods: Dict[str, Any] = {
        "Base": {
            segment: segment_metrics(
                context["base_prediction"],
                context["validation_y"],
                context["masks"][segment],
                context["target_masks"][segment],
            )
            for segment in ("development", "confirmation")
        }
    }
    for method in METHODS:
        alpha = float(selected_alphas[method])
        methods[method] = {"alpha": alpha}
        for segment in ("development", "confirmation"):
            prediction = blended_prediction(
                context["base_prediction"],
                context["retrieved"][method],
                context["target_masks"][segment],
                alpha,
            )
            methods[method][segment] = segment_metrics(
                prediction,
                context["validation_y"],
                context["masks"][segment],
                context["target_masks"][segment],
            )
    confirmation = methods["Query-Consensus-RAG"]["confirmation"]
    base = methods["Base"]["confirmation"]
    latent = methods["Latent-RAG"]["confirmation"]
    time = methods["Time-RAG"]["confirmation"]
    comparisons = {
        "target_improvement_vs_base_pct": relative_improvement(
            base["target_mae"], confirmation["target_mae"]
        ),
        "overall_improvement_vs_base_pct": relative_improvement(
            base["overall_mae"], confirmation["overall_mae"]
        ),
        "target_advantage_vs_latent_pct": relative_improvement(
            latent["target_mae"], confirmation["target_mae"]
        ),
        "target_advantage_vs_time_pct": relative_improvement(
            time["target_mae"], confirmation["target_mae"]
        ),
    }
    gates = config["gates"]["confirmation"]
    discovery = context["discovery"]["confirmation"]
    checks = {
        "risk_error_lift": discovery["error_lift"]
        >= float(config["gates"]["risk_error_lift_min"]),
        "risk_hard_enrichment": discovery["hard_enrichment"]
        >= float(config["gates"]["risk_hard_enrichment_min"]),
        "target_vs_base": comparisons["target_improvement_vs_base_pct"]
        >= float(gates["target_mae_improvement_vs_base_min_pct"]),
        "overall_vs_base": comparisons["overall_improvement_vs_base_pct"]
        >= float(gates["overall_mae_improvement_vs_base_min_pct"]),
        "target_vs_latent": comparisons["target_advantage_vs_latent_pct"]
        > float(gates["target_advantage_vs_latent_min_pct"]),
        "target_vs_time": comparisons["target_advantage_vs_time_pct"]
        > float(gates["target_advantage_vs_time_min_pct"]),
    }
    result = {
        "dataset": context["dataset"],
        "model": context["model"],
        "role": context["role"],
        "methods": methods,
        "comparisons": comparisons,
        "discovery": context["discovery"],
        "latent_dimensions": context["latent_dimensions"],
        "latent_explained_variance": context["latent_explained_variance"],
        "gate": {
            "checks": checks,
            "passed_checks": int(sum(checks.values())),
            "required_checks": int(len(checks)),
            "passed": bool(all(checks.values())),
        },
        "parameter_updates": 0,
        "validation_labels_used_for_retrieval": False,
        "test_accessed": False,
    }
    _write_json(context["combo_dir"] / "results.json", result)
    return result


def development_gate(
    context: Mapping[str, Any],
    selected_alphas: Mapping[str, float],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    metrics: Dict[str, Dict[str, float | int]] = {
        "Base": segment_metrics(
            context["base_prediction"],
            context["validation_y"],
            context["masks"]["development"],
            context["target_masks"]["development"],
        )
    }
    for method in METHODS:
        prediction = blended_prediction(
            context["base_prediction"],
            context["retrieved"][method],
            context["target_masks"]["development"],
            selected_alphas[method],
        )
        metrics[method] = segment_metrics(
            prediction,
            context["validation_y"],
            context["masks"]["development"],
            context["target_masks"]["development"],
        )
    consensus = metrics["Query-Consensus-RAG"]
    comparisons = {
        "target_improvement_vs_base_pct": relative_improvement(
            metrics["Base"]["target_mae"], consensus["target_mae"]
        ),
        "target_advantage_vs_latent_pct": relative_improvement(
            metrics["Latent-RAG"]["target_mae"], consensus["target_mae"]
        ),
        "target_advantage_vs_time_pct": relative_improvement(
            metrics["Time-RAG"]["target_mae"], consensus["target_mae"]
        ),
    }
    gates = config["gates"]["development"]
    checks = {
        "nonzero_alpha": selected_alphas["Query-Consensus-RAG"]
        >= float(gates["selected_alpha_min"]),
        "target_vs_base": comparisons["target_improvement_vs_base_pct"]
        >= float(gates["target_mae_improvement_vs_base_min_pct"]),
        "target_vs_latent": comparisons["target_advantage_vs_latent_pct"]
        > float(gates["target_advantage_vs_latent_min_pct"]),
        "target_vs_time": comparisons["target_advantage_vs_time_pct"]
        > float(gates["target_advantage_vs_time_min_pct"]),
    }
    return {
        "metrics": metrics,
        "comparisons": comparisons,
        "checks": checks,
        "passed": bool(all(checks.values())),
    }


def plot_results(
    alpha_curves: Mapping[str, Any],
    combinations: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
) -> None:
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 4.5), constrained_layout=True)
    for method, color in zip(METHODS, ("#777777", "#009e73", "#0072b2")):
        points = alpha_curves[method]
        axes[0].plot(
            [point["alpha"] for point in points],
            [point["target_mae"] for point in points],
            marker="o",
            label=method,
            color=color,
        )
    axes[0].set_title("ETTh1 development alpha selection")
    axes[0].set_xlabel("retrieval fusion alpha")
    axes[0].set_ylabel("risk-target MAE")
    axes[0].legend(fontsize=8)
    labels = list(combinations)
    values = [
        combinations[key]["comparisons"]["target_improvement_vs_base_pct"]
        for key in labels
    ]
    colors = ["#009e73" if value >= 0.0 else "#d55e00" for value in values]
    axes[1].bar([label.replace("::", "\n") for label in labels], values, color=colors)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].axhline(0.2, color="#0072b2", linewidth=0.8, linestyle="--", label="0.20% gate")
    axes[1].set_title("Frozen Query-Consensus-RAG target change")
    axes[1].set_ylabel("improvement vs Base (%)")
    axes[1].legend(fontsize=8)
    figure.savefig(output_dir / "figures" / "inference_time_summary.png", dpi=180, bbox_inches="tight")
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
    development_item = config["combinations"][0]
    if not str(development_item["role"]).startswith("development_"):
        raise ValueError("The first combination must be the alpha-development combination")
    print(f"Preparing {development_item['dataset']}::{development_item['model']}", flush=True)
    development_context = prepare_combination(development_item, config, output_dir)
    selected_alphas, alpha_curves = select_alphas(
        development_context["base_prediction"],
        development_context["retrieved"],
        development_context["validation_y"],
        development_context["masks"]["development"],
        development_context["target_masks"]["development"],
        [float(value) for value in config["experiment"]["alpha_grid"]],
    )
    dev_gate = development_gate(development_context, selected_alphas, config)
    combinations: Dict[str, Any] = {}
    key = f"{development_context['dataset']}::{development_context['model']}"
    combinations[key] = evaluate_combination(development_context, selected_alphas, config)
    if dev_gate["passed"]:
        for item in config["combinations"][1:]:
            print(f"Preparing {item['dataset']}::{item['model']}", flush=True)
            context = prepare_combination(item, config, output_dir)
            combo_key = f"{context['dataset']}::{context['model']}"
            combinations[combo_key] = evaluate_combination(context, selected_alphas, config)
    frozen = [
        key
        for key, value in combinations.items()
        if str(value["role"]).startswith("frozen_")
    ]
    frozen_passed = [key for key in frozen if combinations[key]["gate"]["passed"]]
    project_passed = bool(
        dev_gate["passed"] and frozen and len(frozen_passed) == len(frozen)
    )
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "frozen_model": True,
            "parameter_updates": 0,
            "validation_labels_used_for_retrieval": False,
            "test_accessed": False,
            "risk_percent": config["retrieval"]["risk_percent"],
        },
        "selected_alphas": selected_alphas,
        "alpha_curves": alpha_curves,
        "development_gate": dev_gate,
        "combinations": combinations,
        "project_gate": {
            "frozen_combinations": frozen,
            "passed_combinations": frozen_passed,
            "required_passes": int(len(frozen)),
            "passed": project_passed,
            "status": "GO" if project_passed else "NO-GO",
        },
    }
    plot_results(alpha_curves, combinations, output_dir)
    _write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)
    print(f"Project gate: {summary['project_gate']['status']}", flush=True)


if __name__ == "__main__":
    main()
