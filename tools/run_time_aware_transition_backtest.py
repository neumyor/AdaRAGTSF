#!/usr/bin/env python3
"""Rolling train-internal backtest for time-aware transition-demand matching."""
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
import pandas as pd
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
    _data_args,
    build_model,
    predict_and_represent,
    sample_standardized_mae,
    scale_floor_from_train,
)
from tools.run_model_conditioned_transition_rag import (
    normalized_transitions,
    rank_fraction,
    top_percent_mask,
    train_forecaster,
    train_transition_novelty,
)
from tools.tail_synthesis_utils import causal_topk_neighbors, collect_windows


EPS = 1.0e-8
METHODS = ("Rarity-Max", "Latent-Mean", "Latent-Time", "Time-Model-Consensus")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run time-aware transition rolling backtest")
    parser.add_argument("--config", required=True, type=Path)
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


def window_forecast_timestamps(
    dataset_config: Mapping[str, Any],
    starts: np.ndarray,
    seq_len: int,
) -> pd.DatetimeIndex:
    csv_path = _project_path(
        str(Path(dataset_config["root_path"]) / str(dataset_config["data_path"]))
    )
    rows = np.asarray(starts, dtype=np.int64) + int(seq_len)
    if np.any(rows < 0):
        raise ValueError("Window timestamp rows fall outside the source CSV")
    dates = pd.to_datetime(
        pd.read_csv(csv_path, usecols=["date"], nrows=int(rows.max()) + 1)["date"]
    )
    if np.any(rows >= dates.shape[0]):
        raise ValueError("Window timestamp rows fall outside the source CSV")
    return pd.DatetimeIndex(dates.iloc[rows].to_numpy())


def calendar_features(timestamps: pd.DatetimeIndex) -> np.ndarray:
    hour = timestamps.hour.to_numpy(dtype=np.float32) + timestamps.minute.to_numpy(
        dtype=np.float32
    ) / 60.0
    weekday = timestamps.dayofweek.to_numpy(dtype=np.float32) + hour / 24.0
    year_length = np.where(timestamps.is_leap_year, 366.0, 365.0).astype(np.float32)
    year_phase = (timestamps.dayofyear.to_numpy(dtype=np.float32) - 1.0 + hour / 24.0) / year_length
    angles = (
        2.0 * np.pi * hour / 24.0,
        2.0 * np.pi * weekday / 7.0,
        2.0 * np.pi * year_phase,
    )
    return np.column_stack(
        [function(angle) for angle in angles for function in (np.sin, np.cos)]
    ).astype(np.float32)


def timestamp_hours(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return (timestamps.asi8.astype(np.float64) / 3.6e12).astype(np.float64)


def past_only_standardize(
    train_series: np.ndarray,
    cutoff: int,
    *arrays: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Refit an affine scale from unique time points strictly before a fold query."""

    if int(cutoff) <= 0 or int(cutoff) > train_series.shape[0]:
        raise ValueError("Past-only scaling cutoff falls outside the train series")
    fit_values = np.asarray(train_series[: int(cutoff)], dtype=np.float32)
    mean = fit_values.mean(axis=0).astype(np.float32)
    std = fit_values.std(axis=0).astype(np.float32)
    std = np.where(std > EPS, std, 1.0).astype(np.float32)
    transformed = tuple(
        ((np.asarray(array, dtype=np.float32) - mean[None, None, :]) / std[None, None, :]).astype(
            np.float32
        )
        for array in arrays
    )
    return transformed, mean, std


def time_aware_neighbor_rows(
    reference_embedding: np.ndarray,
    query_embedding: np.ndarray,
    reference_calendar: np.ndarray,
    query_calendar: np.ndarray,
    reference_hours: np.ndarray,
    query_hours: np.ndarray,
    candidates: int,
    selected: int,
    calendar_weight: float,
    recency_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rerank latent candidates by cyclical calendar match and recency."""

    count = min(int(candidates), reference_embedding.shape[0])
    latent_distance, latent_rows = NearestNeighbors(n_neighbors=count).fit(
        reference_embedding
    ).kneighbors(query_embedding)
    candidate_calendar = reference_calendar[latent_rows]
    calendar_distance = np.sqrt(
        np.mean((candidate_calendar - query_calendar[:, None, :]) ** 2, axis=2)
    )
    age = np.maximum(query_hours[:, None] - reference_hours[latent_rows], 0.0)
    reference_span = max(float(reference_hours.max() - reference_hours.min()), 1.0)
    recency_distance = np.log1p(age) / np.log1p(reference_span)
    latent_scale = max(float(np.median(latent_distance)), EPS)
    calendar_scale = max(float(np.median(calendar_distance)), EPS)
    combined = (
        latent_distance / latent_scale
        + float(calendar_weight) * calendar_distance / calendar_scale
        + float(recency_weight) * recency_distance
    )
    order = np.argsort(combined, axis=1)
    take = min(int(selected), count)
    time_rows = np.take_along_axis(latent_rows, order[:, :take], axis=1)
    return latent_rows, time_rows, latent_distance, combined


def mc_dropout_predictions(
    model: torch.nn.Module,
    histories: np.ndarray,
    passes: int,
    batch_size: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-model predictive mean and disagreement with dropout active."""

    if seed is not None:
        torch.manual_seed(int(seed))
    predictions = []
    model.train()
    with torch.no_grad():
        for _ in range(int(passes)):
            rows = []
            for start in range(0, histories.shape[0], int(batch_size)):
                batch = torch.from_numpy(histories[start : start + int(batch_size)]).float()
                rows.append(model(batch, None, None, None).detach().cpu().numpy().astype(np.float32))
            predictions.append(np.concatenate(rows, axis=0))
    model.eval()
    values = np.stack(predictions, axis=0)
    return values.mean(axis=0).astype(np.float32), values.std(axis=0).astype(np.float32)


def choose_donor_from_prototype(
    candidates: np.ndarray,
    reference_transition: np.ndarray,
    prototype: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    candidate_transition = reference_transition[candidates]
    distance = np.sqrt(
        np.mean((candidate_transition - prototype[:, None, :]) ** 2, axis=2)
    )
    position = np.argmin(distance, axis=1)
    rows = candidates[np.arange(candidates.shape[0]), position]
    return rows.astype(np.int64), reference_transition[rows]


def rms_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((np.asarray(left) - np.asarray(right)) ** 2, axis=1)).astype(
        np.float32
    )


def _relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / max(abs(control), EPS))


def train_or_load_fold_model(
    dataset_name: str,
    model_name: str,
    fold_index: int,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    query_x: np.ndarray,
    config: Mapping[str, Any],
    combo_dir: Path,
    force: bool,
) -> tuple[torch.nn.Module, Dict[str, np.ndarray], Dict[str, Any]]:
    fold_dir = combo_dir / "folds" / str(fold_index)
    checkpoint = fold_dir / "checkpoint.pth"
    artifacts_path = fold_dir / "artifacts.npz"
    training_path = fold_dir / "training.json"
    model = build_model(model_name, reference_x.shape[2], config)
    if checkpoint.exists() and artifacts_path.exists() and training_path.exists() and not force:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        with np.load(artifacts_path, allow_pickle=False) as bundle:
            artifacts = {name: np.asarray(bundle[name], dtype=np.float32) for name in bundle.files}
        return model.eval(), artifacts, json.loads(training_path.read_text())

    fold_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {dataset_name}::{model_name} fold={fold_index}", flush=True)
    model, training = train_forecaster(
        model_name,
        reference_x,
        reference_y,
        config,
        int(config["experiment"]["seed"]) + int(fold_index),
    )
    batch_size = int(config["training"]["eval_batch_size"])
    pool_bins = int(config["backtest"]["representation_pool_bins"])
    _, reference_representation = predict_and_represent(
        model_name, model, reference_x, batch_size, pool_bins
    )
    query_prediction, query_representation = predict_and_represent(
        model_name, model, query_x, batch_size, pool_bins
    )
    artifacts = {
        "reference_representation": reference_representation,
        "query_representation": query_representation,
        "query_prediction": query_prediction,
    }
    torch.save(model.state_dict(), checkpoint)
    np.savez_compressed(artifacts_path, **artifacts)
    _write_json(
        training_path,
        {
            **training,
            "dataset": dataset_name,
            "model": model_name,
            "fold": int(fold_index),
            "reference_windows": int(reference_x.shape[0]),
            "query_windows": int(query_x.shape[0]),
            "validation_accessed": False,
            "test_accessed": False,
        },
    )
    return model.eval(), artifacts, training


def evaluate_fold(
    dataset_name: str,
    model_name: str,
    fold_index: int,
    fold: Mapping[str, Any],
    sampled_rows: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    train_series: np.ndarray,
    train_series_offset: int,
    timestamps: pd.DatetimeIndex,
    config: Mapping[str, Any],
    combo_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    total = train_x.shape[0]
    reference_boundary = int(np.floor(total * float(fold["reference_end_fraction"])))
    query_boundary = int(np.floor(total * float(fold["query_end_fraction"])))
    span = int(config["window"]["seq_len"] + config["window"]["pred_len"])
    query_rows = sampled_rows[
        (sampled_rows >= reference_boundary) & (sampled_rows < query_boundary)
    ]
    if query_rows.size < 100:
        raise ValueError("Backtest query block is too small")
    first_query_start = int(train_starts[query_rows].min())
    reference_rows = sampled_rows[train_starts[sampled_rows] + span <= first_query_start]
    if reference_rows.size < 500:
        raise ValueError("Backtest reference block is too small")

    local_cutoff = first_query_start - int(train_series_offset)
    if str(config["backtest"]["fold_scaling"]) != "past_reference_unique_timesteps":
        raise ValueError("Unsupported fold_scaling protocol")
    (reference_x, reference_y, query_x, query_y), fold_mean, fold_std = past_only_standardize(
        train_series,
        local_cutoff,
        train_x[reference_rows],
        train_y[reference_rows],
        train_x[query_rows],
        train_y[query_rows],
    )
    reference_starts = train_starts[reference_rows]
    model, artifacts, training = train_or_load_fold_model(
        dataset_name,
        model_name,
        fold_index,
        reference_x,
        reference_y,
        query_x,
        config,
        combo_dir,
        force,
    )

    scaler = StandardScaler().fit(artifacts["reference_representation"])
    reference_scaled = scaler.transform(artifacts["reference_representation"]).astype(np.float32)
    query_scaled = scaler.transform(artifacts["query_representation"]).astype(np.float32)
    dimensions = min(
        int(config["backtest"]["latent_pca_dimensions"]),
        reference_scaled.shape[0] - 1,
        reference_scaled.shape[1],
    )
    projector = PCA(
        n_components=dimensions,
        whiten=True,
        svd_solver="randomized",
        random_state=int(config["experiment"]["seed"]) + fold_index,
    )
    reference_embedding = projector.fit_transform(reference_scaled).astype(np.float32)
    query_embedding = projector.transform(query_scaled).astype(np.float32)

    scale_floor = scale_floor_from_train(
        reference_x, float(config["backtest"]["transition_scale_floor_quantile"])
    )
    reference_transition = normalized_transitions(reference_x, reference_y, scale_floor)
    query_transition = normalized_transitions(query_x, query_y, scale_floor)
    novelty_neighbors, _ = causal_topk_neighbors(
        reference_embedding,
        reference_embedding,
        reference_starts,
        reference_starts,
        window_span=span,
        topk=int(config["backtest"]["transition_novelty_neighbors"]),
        query_chunk_size=int(config["backtest"]["query_chunk_size"]),
    )
    reference_novelty, _ = train_transition_novelty(
        reference_transition,
        novelty_neighbors,
        int(config["backtest"]["minimum_novelty_neighbors"]),
    )

    reference_calendar = calendar_features(timestamps[reference_rows])
    query_calendar = calendar_features(timestamps[query_rows])
    reference_hours = timestamp_hours(timestamps[reference_rows])
    query_hours = timestamp_hours(timestamps[query_rows])
    latent_candidates, time_rows, latent_distances, _ = time_aware_neighbor_rows(
        reference_embedding,
        query_embedding,
        reference_calendar,
        query_calendar,
        reference_hours,
        query_hours,
        int(config["backtest"]["latent_candidates"]),
        int(config["backtest"]["selected_neighbors"]),
        float(config["backtest"]["calendar_weight"]),
        float(config["backtest"]["recency_weight"]),
    )
    selected_count = min(
        int(config["backtest"]["selected_neighbors"]), latent_candidates.shape[1]
    )
    latent_rows = latent_candidates[:, :selected_count]

    finite_novelty = reference_novelty[np.isfinite(reference_novelty)]
    fallback_novelty = float(np.median(finite_novelty))
    candidate_novelty = reference_novelty[latent_candidates]
    candidate_novelty = np.where(
        np.isfinite(candidate_novelty), candidate_novelty, fallback_novelty
    )
    rarity_position = np.argmax(candidate_novelty, axis=1)
    rarity_rows = latent_candidates[np.arange(query_rows.size), rarity_position]
    rarity_prototype = reference_transition[rarity_rows]
    latent_prototype = reference_transition[latent_rows].mean(axis=1)
    time_prototype = reference_transition[time_rows].mean(axis=1)

    mc_mean, mc_std = mc_dropout_predictions(
        model,
        query_x,
        int(config["backtest"]["mc_dropout_passes"]),
        int(config["training"]["eval_batch_size"]),
        seed=(
            int(config["experiment"]["seed"])
            + 1000 * int(fold_index)
            + sum(ord(character) for character in dataset_name + model_name)
        ),
    )
    model_transition = normalized_transitions(query_x, mc_mean, scale_floor)
    consensus_weight = float(config["backtest"]["model_consensus_weight"])
    consensus_prototype = (
        (1.0 - consensus_weight) * time_prototype
        + consensus_weight * model_transition
    ).astype(np.float32)
    prototypes = {
        "Rarity-Max": rarity_prototype,
        "Latent-Mean": latent_prototype,
        "Latent-Time": time_prototype,
        "Time-Model-Consensus": consensus_prototype,
    }
    donor_transitions: Dict[str, np.ndarray] = {"Rarity-Max": rarity_prototype}
    donor_rows: Dict[str, np.ndarray] = {"Rarity-Max": rarity_rows}
    for name in METHODS[1:]:
        rows, transition = choose_donor_from_prototype(
            latent_candidates, reference_transition, prototypes[name]
        )
        donor_rows[name] = rows
        donor_transitions[name] = transition

    method_metrics: Dict[str, Any] = {}
    for name in METHODS:
        prototype_error = rms_rows(prototypes[name], query_transition)
        donor_error = rms_rows(donor_transitions[name], query_transition)
        method_metrics[name] = {
            "prototype_rms": float(np.mean(prototype_error)),
            "donor_rms": float(np.mean(donor_error)),
            "prototype_rms_by_query": prototype_error,
            "donor_rms_by_query": donor_error,
            "unique_donor_fraction": float(np.unique(donor_rows[name]).size / query_rows.size),
        }

    time_transition = reference_transition[time_rows]
    time_dispersion = np.sqrt(
        np.mean((time_transition - time_transition.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2))
    )
    query_scale = np.maximum(query_x.std(axis=1), scale_floor[None, :])
    uncertainty = np.mean(mc_std / query_scale[:, None, :], axis=(1, 2))
    latent_distance = latent_distances[:, :selected_count].mean(axis=1)
    risk = (
        np.maximum(rank_fraction(latent_distance), EPS)
        * np.maximum(rank_fraction(time_dispersion), EPS)
        * np.maximum(rank_fraction(uncertainty), EPS)
    ) ** (1.0 / 3.0)
    base_error = sample_standardized_mae(artifacts["query_prediction"], query_y)
    all_rows = np.ones(query_rows.size, dtype=bool)
    risk_mask = top_percent_mask(risk, all_rows, float(config["backtest"]["risk_percent"]))
    hard_mask = top_percent_mask(base_error, all_rows, float(config["backtest"]["risk_percent"]))
    risk_metrics = {
        "risk_error_spearman": float(spearmanr(risk, base_error).statistic),
        "risk_oracle_gap_spearman": float(
            spearmanr(risk, method_metrics["Latent-Time"]["prototype_rms_by_query"]).statistic
        ),
        "hard_enrichment": float(np.mean(hard_mask[risk_mask]) / np.mean(hard_mask)),
        "target_error_lift": float(np.mean(base_error[risk_mask]) / np.mean(base_error)),
        "mc_uncertainty_mean": float(np.mean(uncertainty)),
    }
    public_methods = {
        name: {
            key: value
            for key, value in metrics.items()
            if not key.endswith("_by_query")
        }
        for name, metrics in method_metrics.items()
    }
    result = {
        "fold": int(fold_index),
        "reference_windows": int(reference_rows.size),
        "query_windows": int(query_rows.size),
        "reference_end_timestamp": str(timestamps[reference_rows[-1]]),
        "query_start_timestamp": str(timestamps[query_rows[0]]),
        "query_end_timestamp": str(timestamps[query_rows[-1]]),
        "methods": public_methods,
        "risk": risk_metrics,
        "latent_dimensions": int(dimensions),
        "latent_explained_variance": float(np.sum(projector.explained_variance_ratio_)),
        "fold_scaler_fit_unique_timesteps": int(local_cutoff),
        "fold_scaler_mean": fold_mean,
        "fold_scaler_std": fold_std,
        "validation_accessed": False,
        "test_accessed": False,
    }
    fold_dir = combo_dir / "folds" / str(fold_index)
    np.savez_compressed(
        fold_dir / "diagnostics.npz",
        query_rows=query_rows,
        reference_rows=reference_rows,
        risk=risk,
        base_error=base_error,
        uncertainty=uncertainty,
        time_dispersion=time_dispersion,
        **{
            f"{name.lower().replace('-', '_')}_donor_rows": reference_rows[rows]
            for name, rows in donor_rows.items()
        },
        **{
            f"{name.lower().replace('-', '_')}_prototype_error": metrics[
                "prototype_rms_by_query"
            ]
            for name, metrics in method_metrics.items()
        },
        **{
            f"{name.lower().replace('-', '_')}_donor_error": metrics["donor_rms_by_query"]
            for name, metrics in method_metrics.items()
        },
    )
    _write_json(fold_dir / "results.json", result)
    del model
    gc.collect()
    return result


def _mean_std(values: list[float]) -> Dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=0)),
        "fold_values": array,
    }


def plot_combination(result: Mapping[str, Any], combo_dir: Path) -> None:
    labels = list(METHODS)
    colors = ("#d55e00", "#777777", "#009e73", "#0072b2")
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    for axis, metric, title in (
        (axes[0], "prototype_rms", "Transition prototype RMS"),
        (axes[1], "donor_rms", "Retrieved donor RMS"),
    ):
        means = [result["aggregate"][name][metric]["mean"] for name in labels]
        errors = [result["aggregate"][name][metric]["std"] for name in labels]
        axis.bar(labels, means, yerr=errors, color=colors, capsize=3)
        axis.set_title(title + " (lower is better)")
        axis.tick_params(axis="x", rotation=18)
        axis.set_ylabel("normalized transition RMS")
    figure.suptitle(f"{result['dataset']} × {result['model']}: rolling train-only backtest")
    figure.savefig(
        combo_dir / "figures" / "method_comparison.png", dpi=180, bbox_inches="tight"
    )
    plt.close(figure)


def analyze_combination(
    item: Mapping[str, Any],
    config: Mapping[str, Any],
    output_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    role = str(item["role"])
    combo_dir = output_dir / "combinations" / dataset_name / model_name
    (combo_dir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"\nLoading train only: {dataset_name}::{model_name}", flush=True)
    args = _data_args(config["datasets"][dataset_name], config)
    train_data, _ = data_provider(args, flag="train")
    train_x, train_y, train_starts = collect_windows(train_data)
    timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name],
        train_starts,
        int(config["window"]["seq_len"]),
    )
    stride = int(config["datasets"][dataset_name]["evaluation_stride"])
    sampled_rows = np.arange(0, train_x.shape[0], stride, dtype=np.int64)
    fold_results = [
        evaluate_fold(
            dataset_name,
            model_name,
            fold_index,
            fold,
            sampled_rows,
            train_x,
            train_y,
            train_starts,
            np.asarray(train_data.data_x, dtype=np.float32),
            int(train_data.window_start_offset),
            timestamps,
            config,
            combo_dir,
            force,
        )
        for fold_index, fold in enumerate(config["backtest"]["folds"], start=1)
    ]

    aggregate: Dict[str, Any] = {}
    for name in METHODS:
        aggregate[name] = {
            metric: _mean_std(
                [float(fold["methods"][name][metric]) for fold in fold_results]
            )
            for metric in ("prototype_rms", "donor_rms", "unique_donor_fraction")
        }
    risk = {
        metric: _mean_std([float(fold["risk"][metric]) for fold in fold_results])
        for metric in fold_results[0]["risk"]
    }
    latent_prototype = aggregate["Latent-Mean"]["prototype_rms"]["mean"]
    time_prototype = aggregate["Latent-Time"]["prototype_rms"]["mean"]
    latent_donor = aggregate["Latent-Mean"]["donor_rms"]["mean"]
    time_donor = aggregate["Latent-Time"]["donor_rms"]["mean"]
    rarity_prototype = aggregate["Rarity-Max"]["prototype_rms"]["mean"]
    consensus_prototype = aggregate["Time-Model-Consensus"]["prototype_rms"]["mean"]
    rarity_donor = aggregate["Rarity-Max"]["donor_rms"]["mean"]
    latent_consensus_donor = aggregate["Latent-Mean"]["donor_rms"]["mean"]
    time_consensus_donor = aggregate["Latent-Time"]["donor_rms"]["mean"]
    consensus_donor = aggregate["Time-Model-Consensus"]["donor_rms"]["mean"]
    positive_time_folds = sum(
        fold["methods"]["Latent-Time"]["prototype_rms"]
        < fold["methods"]["Latent-Mean"]["prototype_rms"]
        for fold in fold_results
    )
    comparisons = {
        "time_prototype_improvement_vs_latent_pct": _relative_improvement(
            latent_prototype, time_prototype
        ),
        "time_donor_improvement_vs_latent_pct": _relative_improvement(
            latent_donor, time_donor
        ),
        "consensus_prototype_improvement_vs_rarity_pct": _relative_improvement(
            rarity_prototype, consensus_prototype
        ),
        "consensus_prototype_improvement_vs_time_pct": _relative_improvement(
            time_prototype, consensus_prototype
        ),
        "consensus_donor_improvement_vs_rarity_pct": _relative_improvement(
            rarity_donor, consensus_donor
        ),
        "consensus_donor_improvement_vs_latent_pct": _relative_improvement(
            latent_consensus_donor, consensus_donor
        ),
        "consensus_donor_improvement_vs_time_pct": _relative_improvement(
            time_consensus_donor, consensus_donor
        ),
        "positive_time_folds": int(positive_time_folds),
        "positive_consensus_prototype_folds_vs_time": int(
            sum(
                fold["methods"]["Time-Model-Consensus"]["prototype_rms"]
                < fold["methods"]["Latent-Time"]["prototype_rms"]
                for fold in fold_results
            )
        ),
        "positive_consensus_donor_folds_vs_time": int(
            sum(
                fold["methods"]["Time-Model-Consensus"]["donor_rms"]
                < fold["methods"]["Latent-Time"]["donor_rms"]
                for fold in fold_results
            )
        ),
    }
    gates = config["gates"]
    checks = {
        "time_prototype": comparisons["time_prototype_improvement_vs_latent_pct"]
        >= float(gates["time_prototype_improvement_vs_latent_min_pct"]),
        "time_donor": comparisons["time_donor_improvement_vs_latent_pct"]
        >= float(gates["time_donor_improvement_vs_latent_min_pct"]),
        "positive_time_folds": positive_time_folds
        >= int(gates["positive_time_folds_min"]),
        "consensus_vs_rarity": comparisons[
            "consensus_prototype_improvement_vs_rarity_pct"
        ]
        >= float(gates["consensus_improvement_vs_rarity_min_pct"]),
        "consensus_vs_time": comparisons["consensus_prototype_improvement_vs_time_pct"]
        >= float(gates["consensus_improvement_vs_time_min_pct"]),
        "risk_error_spearman": risk["risk_error_spearman"]["mean"]
        >= float(gates["risk_error_spearman_min"]),
        "risk_hard_enrichment": risk["hard_enrichment"]["mean"]
        >= float(gates["risk_hard_enrichment_min"]),
    }
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "role": role,
        "evaluation_stride": stride,
        "available_train_windows": int(train_x.shape[0]),
        "sampled_train_windows": int(sampled_rows.size),
        "folds": fold_results,
        "aggregate": aggregate,
        "comparisons": comparisons,
        "risk": risk,
        "gate": {
            "checks": checks,
            "passed_checks": int(sum(checks.values())),
            "required_checks": int(len(checks)),
            "passed": bool(all(checks.values())),
        },
        "validation_accessed": False,
        "test_accessed": False,
    }
    plot_combination(result, combo_dir)
    _write_json(combo_dir / "results.json", result)
    return result


def plot_cross_combination(
    combinations: Mapping[str, Mapping[str, Any]], output_dir: Path
) -> None:
    columns = list(combinations)
    rows = (
        "Time proto vs latent (%)",
        "Time donor vs latent (%)",
        "Consensus vs rarity (%)",
        "Consensus vs time (%)",
        "Risk-error Spearman",
        "Hard enrichment - 1",
    )
    values = np.asarray(
        [
            [
                combinations[key]["comparisons"][
                    "time_prototype_improvement_vs_latent_pct"
                ],
                combinations[key]["comparisons"]["time_donor_improvement_vs_latent_pct"],
                combinations[key]["comparisons"][
                    "consensus_prototype_improvement_vs_rarity_pct"
                ],
                combinations[key]["comparisons"][
                    "consensus_prototype_improvement_vs_time_pct"
                ],
                combinations[key]["risk"]["risk_error_spearman"]["mean"],
                combinations[key]["risk"]["hard_enrichment"]["mean"] - 1.0,
            ]
            for key in columns
        ],
        dtype=np.float64,
    ).T
    figure, axis = plt.subplots(
        figsize=(4.0 * len(columns), 6.0), constrained_layout=True
    )
    scale = max(1.0, float(np.max(np.abs(values))))
    image_plot = axis.imshow(values, cmap="coolwarm", vmin=-scale, vmax=scale, aspect="auto")
    axis.set_xticks(np.arange(len(columns)), [key.replace("::", "\n") for key in columns])
    axis.set_yticks(np.arange(len(rows)), rows)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, f"{values[row, column]:.3f}", ha="center", va="center")
    axis.set_title("Time-aware rolling backtest diagnostics")
    figure.colorbar(image_plot, ax=axis)
    figure.savefig(
        output_dir / "figures" / "cross_combination_summary.png",
        dpi=180,
        bbox_inches="tight",
    )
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
        combinations[key] = analyze_combination(item, config, output_dir, cli.force)
    frozen = [
        key
        for key, result in combinations.items()
        if str(result["role"]).startswith("frozen_")
    ]
    passed = [key for key in frozen if combinations[key]["gate"]["passed"]]
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "train_internal_rolling_backtest": True,
            "query_futures_hidden_until_scoring": True,
            "validation_accessed": False,
            "test_accessed": False,
            "artificial_samples_created": 0,
            "downstream_augmented_models_trained": 0,
            "methods": METHODS,
        },
        "combinations": combinations,
        "project_gate": {
            "frozen_confirmation_combinations": frozen,
            "passed_combinations": passed,
            "required_passes": int(len(frozen)),
            "passed": bool(len(frozen) > 0 and len(passed) == len(frozen)),
        },
    }
    plot_cross_combination(combinations, output_dir)
    _write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)
    print(
        "Project gate: " + ("GO" if summary["project_gate"]["passed"] else "NO-GO"),
        flush=True,
    )


if __name__ == "__main__":
    main()
