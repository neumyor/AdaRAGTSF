#!/usr/bin/env python3
"""Pre-registered hard-memory inference-time RAG study.

The command is deliberately dry-run by default.  ``--execute`` is required to
load evaluation outcomes and produce results.  Test outcomes have an additional
``--allow-test-labels`` guard so that validation work cannot accidentally consume
the final test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EPS = 1.0e-8
METHODS = (
    "Base",
    "General-RAG-Fixed",
    "General-RAG-Gated",
    "Hard-Memory-RAG",
    "Correctable-Hard-RAG",
    "Dual-Memory-RAG",
)


def load_runtime_dependencies() -> None:
    """Import experiment-only dependencies after the explicit execute guard."""

    global PCA, StandardScaler, average_precision_score, roc_auc_score
    global pd, plt, torch
    global _data_args, aligned_retrieval_forecast, calendar_features, collect_windows
    global data_provider, load_anchor, normalized_transitions, predict_and_represent
    global relative_improvement, sample_standardized_mae, scale_floor_from_train
    global time_aware_neighbor_rows, timestamp_hours, window_forecast_timestamps

    import matplotlib.pyplot as runtime_plt
    import pandas as runtime_pd
    import torch as runtime_torch
    from sklearn.decomposition import PCA as RuntimePCA
    from sklearn.metrics import (
        average_precision_score as runtime_average_precision_score,
    )
    from sklearn.metrics import roc_auc_score as runtime_roc_auc_score
    from sklearn.preprocessing import StandardScaler as RuntimeStandardScaler

    from data_provider.data_factory import data_provider as runtime_data_provider
    from tools.run_hard_sample_geometry_study import (
        _data_args as runtime_data_args,
    )
    from tools.run_hard_sample_geometry_study import (
        predict_and_represent as runtime_predict_and_represent,
    )
    from tools.run_hard_sample_geometry_study import (
        sample_standardized_mae as runtime_sample_standardized_mae,
    )
    from tools.run_hard_sample_geometry_study import (
        scale_floor_from_train as runtime_scale_floor_from_train,
    )
    from tools.run_inference_time_consensus_rag_poc import (
        aligned_retrieval_forecast as runtime_aligned_retrieval_forecast,
    )
    from tools.run_inference_time_consensus_rag_poc import (
        load_anchor as runtime_load_anchor,
    )
    from tools.run_inference_time_consensus_rag_poc import (
        relative_improvement as runtime_relative_improvement,
    )
    from tools.run_model_conditioned_transition_rag import (
        normalized_transitions as runtime_normalized_transitions,
    )
    from tools.run_time_aware_transition_backtest import (
        calendar_features as runtime_calendar_features,
    )
    from tools.run_time_aware_transition_backtest import (
        time_aware_neighbor_rows as runtime_time_aware_neighbor_rows,
    )
    from tools.run_time_aware_transition_backtest import (
        timestamp_hours as runtime_timestamp_hours,
    )
    from tools.run_time_aware_transition_backtest import (
        window_forecast_timestamps as runtime_window_forecast_timestamps,
    )
    from tools.tail_synthesis_utils import collect_windows as runtime_collect_windows

    PCA = RuntimePCA
    StandardScaler = RuntimeStandardScaler
    average_precision_score = runtime_average_precision_score
    roc_auc_score = runtime_roc_auc_score
    pd = runtime_pd
    plt = runtime_plt
    torch = runtime_torch
    _data_args = runtime_data_args
    aligned_retrieval_forecast = runtime_aligned_retrieval_forecast
    calendar_features = runtime_calendar_features
    collect_windows = runtime_collect_windows
    data_provider = runtime_data_provider
    load_anchor = runtime_load_anchor
    normalized_transitions = runtime_normalized_transitions
    predict_and_represent = runtime_predict_and_represent
    relative_improvement = runtime_relative_improvement
    sample_standardized_mae = runtime_sample_standardized_mae
    scale_floor_from_train = runtime_scale_floor_from_train
    time_aware_neighbor_rows = runtime_time_aware_neighbor_rows
    timestamp_hours = runtime_timestamp_hours
    window_forecast_timestamps = runtime_window_forecast_timestamps


def top_percent_mask(
    values: np.ndarray, eligible: np.ndarray, percent: float
) -> np.ndarray:
    """Deterministically select the largest values inside an eligible subset."""

    scores = np.asarray(values, dtype=np.float64)
    allowed = np.asarray(eligible, dtype=bool)
    rows = np.flatnonzero(allowed)
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    order = np.argsort(scores[rows], kind="stable")
    output = np.zeros(scores.shape[0], dtype=bool)
    output[rows[order[-count:]]] = True
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze temporal hard-sample transfer and hard-memory inference RAG"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the registered validation/test evaluation; omitted means plan-only.",
    )
    parser.add_argument(
        "--allow-test-labels",
        action="store_true",
        help="Required in addition to --execute when evaluation.split=test.",
    )
    return parser.parse_args()


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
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


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(dict(payload)), ensure_ascii=False, indent=2) + "\n"
    )


def load_config(path: Path) -> tuple[Dict[str, Any], str]:
    raw = path.expanduser().resolve().read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def validate_config(config: Mapping[str, Any]) -> None:
    split = str(config["evaluation"]["split"])
    if split not in {"val", "test"}:
        raise ValueError("evaluation.split must be val or test")
    if not 0.0 < float(config["memory"]["hard_percent"]) < 100.0:
        raise ValueError("memory.hard_percent must be in (0, 100)")
    if not 0.0 <= float(config["gating"]["max_alpha"]) <= 1.0:
        raise ValueError("gating.max_alpha must be in [0, 1]")
    threshold = float(config["gating"]["reliability_threshold"])
    if not 0.0 <= threshold < 1.0:
        raise ValueError("gating.reliability_threshold must be in [0, 1)")
    if int(config["evaluation"]["temporal_blocks"]) < 1:
        raise ValueError("evaluation.temporal_blocks must be positive")
    if not config.get("combinations"):
        raise ValueError("At least one dataset/model combination is required")


def empirical_percentile(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map independent values to a fixed reference empirical CDF."""

    ref = np.sort(np.asarray(reference, dtype=np.float64).reshape(-1))
    query = np.asarray(values, dtype=np.float64)
    if ref.size == 0 or not np.all(np.isfinite(ref)):
        raise ValueError("Calibration reference must be finite and non-empty")
    return (np.searchsorted(ref, query, side="right") / ref.size).astype(np.float32)


def reliability_from_calibration(
    distance: np.ndarray,
    dispersion: np.ndarray,
    calibration: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Label-free support score; smaller distance/dispersion means safer RAG."""

    support = 1.0 - empirical_percentile(calibration["distance"], distance)
    consistency = 1.0 - empirical_percentile(
        calibration["dispersion"], dispersion
    )
    return np.sqrt(np.clip(support * consistency, 0.0, 1.0)).astype(np.float32)


def reliability_alpha(
    reliability: np.ndarray, threshold: float, max_alpha: float
) -> np.ndarray:
    score = np.asarray(reliability, dtype=np.float32)
    scaled = np.clip((score - float(threshold)) / (1.0 - float(threshold)), 0.0, 1.0)
    return (float(max_alpha) * scaled).astype(np.float32)


def correctable_hard_mask(
    base_error: np.ndarray,
    rag_error: np.ndarray,
    hard_percent: float,
    minimum_gain_percent: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OOF-hard and the subset on which OOF RAG beats Base by a margin."""

    base = np.asarray(base_error, dtype=np.float32)
    rag = np.asarray(rag_error, dtype=np.float32)
    all_rows = np.ones(base.shape[0], dtype=bool)
    hard = top_percent_mask(base, all_rows, float(hard_percent))
    required = base * (1.0 - float(minimum_gain_percent) / 100.0)
    return hard, hard & (rag < required)


def contiguous_block_masks(length: int, blocks: int) -> Dict[str, np.ndarray]:
    output: Dict[str, np.ndarray] = {}
    for index, rows in enumerate(np.array_split(np.arange(int(length)), int(blocks)), 1):
        mask = np.zeros(int(length), dtype=bool)
        mask[rows] = True
        output[f"block_{index}"] = mask
    return output


def safe_residual_blend(
    base: np.ndarray,
    retrieved: np.ndarray,
    alpha: np.ndarray | float,
    query_scale: np.ndarray,
    clip_scale: float,
) -> np.ndarray:
    """Add a bounded RAG residual; alpha=0 preserves Base bit-for-bit."""

    base_array = np.asarray(base, dtype=np.float32)
    correction = np.asarray(retrieved, dtype=np.float32) - base_array
    bound = float(clip_scale) * np.asarray(query_scale, dtype=np.float32)[:, None, :]
    correction = np.clip(correction, -bound, bound)
    weights = np.asarray(alpha, dtype=np.float32)
    if weights.ndim == 0:
        weights = np.full(base_array.shape[0], float(weights), dtype=np.float32)
    return (base_array + weights[:, None, None] * correction).astype(np.float32)


def dual_memory_forecast(
    general: np.ndarray,
    correctable: np.ndarray,
    general_reliability: np.ndarray,
    correctable_reliability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(general_reliability, dtype=np.float32)
    right = np.asarray(correctable_reliability, dtype=np.float32)
    denominator = np.maximum(left + right, EPS)
    forecast = (
        left[:, None, None] * np.asarray(general, dtype=np.float32)
        + right[:, None, None] * np.asarray(correctable, dtype=np.float32)
    ) / denominator[:, None, None]
    return forecast.astype(np.float32), np.maximum(left, right).astype(np.float32)


def binary_ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    target = np.asarray(labels, dtype=bool)
    value = np.asarray(scores, dtype=np.float64)
    if target.size == 0 or np.unique(target).size < 2:
        return {"auroc": float("nan"), "average_precision": float("nan")}
    return {
        "auroc": float(roc_auc_score(target, value)),
        "average_precision": float(average_precision_score(target, value)),
    }


def sample_mse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean(
        (np.asarray(prediction, dtype=np.float32) - np.asarray(target, dtype=np.float32))
        ** 2,
        axis=(1, 2),
    )


def subset_metrics(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> Dict[str, float | int]:
    selected = np.asarray(mask, dtype=bool)
    if not np.any(selected):
        return {"count": 0, "mae": float("nan"), "mse": float("nan")}
    return {
        "count": int(np.count_nonzero(selected)),
        "mae": float(np.mean(sample_standardized_mae(prediction, target)[selected])),
        "mse": float(np.mean(sample_mse(prediction, target)[selected])),
    }


def fit_embedding(
    reference_representation: np.ndarray,
    query_representation: np.ndarray,
    dimensions: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler().fit(reference_representation)
    reference = scaler.transform(reference_representation).astype(np.float32)
    query = scaler.transform(query_representation).astype(np.float32)
    count = min(int(dimensions), reference.shape[0] - 1, reference.shape[1])
    projector = PCA(
        n_components=count,
        whiten=True,
        svd_solver="randomized",
        random_state=int(seed),
    )
    return (
        projector.fit_transform(reference).astype(np.float32),
        projector.transform(query).astype(np.float32),
    )


def retrieve_memory(
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    reference_embedding: np.ndarray,
    reference_timestamps: pd.DatetimeIndex,
    query_x: np.ndarray,
    query_embedding: np.ndarray,
    query_timestamps: pd.DatetimeIndex,
    scale_floor: np.ndarray,
    retrieval: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    if reference_x.shape[0] < 2:
        raise ValueError("A retrieval memory must contain at least two rows")
    candidates = min(int(retrieval["latent_candidates"]), reference_x.shape[0])
    selected = min(int(retrieval["selected_neighbors"]), candidates)
    _, rows, _, _ = time_aware_neighbor_rows(
        reference_embedding,
        query_embedding,
        calendar_features(reference_timestamps),
        calendar_features(query_timestamps),
        timestamp_hours(reference_timestamps),
        timestamp_hours(query_timestamps),
        candidates,
        selected,
        float(retrieval["calendar_weight"]),
        float(retrieval["recency_weight"]),
    )
    forecast = aligned_retrieval_forecast(
        query_x,
        reference_x,
        reference_y,
        rows,
        scale_floor,
        float(retrieval["scale_ratio_min"]),
        float(retrieval["scale_ratio_max"]),
        int(retrieval["query_chunk_size"]),
    )
    chosen_embedding = reference_embedding[rows]
    distance = np.sqrt(
        np.mean((chosen_embedding - query_embedding[:, None, :]) ** 2, axis=(1, 2))
    )
    transition = normalized_transitions(reference_x, reference_y, scale_floor)[rows]
    dispersion = np.sqrt(
        np.mean(
            (transition - transition.mean(axis=1, keepdims=True)) ** 2,
            axis=(1, 2),
        )
    )
    return {
        "prediction": forecast,
        "distance": distance.astype(np.float32),
        "dispersion": dispersion.astype(np.float32),
        "donor_rows": rows.astype(np.int64),
    }


def _fold_scaled_windows(
    train_x: np.ndarray,
    train_y: np.ndarray,
    rows: np.ndarray,
    fold_result: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(fold_result["fold_scaler_mean"], dtype=np.float32)
    std = np.asarray(fold_result["fold_scaler_std"], dtype=np.float32)
    return (
        ((train_x[rows] - mean[None, None, :]) / std[None, None, :]).astype(np.float32),
        ((train_y[rows] - mean[None, None, :]) / std[None, None, :]).astype(np.float32),
    )


def build_oof_memory(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_timestamps: pd.DatetimeIndex,
    backtest_root: Path,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recover chronological OOF hard/correctable rows from frozen fold artifacts."""

    hard_rows: list[np.ndarray] = []
    correctable_rows: list[np.ndarray] = []
    hard_rows_by_fold: Dict[str, np.ndarray] = {}
    pooled_base_error: list[np.ndarray] = []
    pooled_rag_error: list[np.ndarray] = []
    oof_properties: Dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "base_error",
            "latent_distance",
            "donor_dispersion",
            "oracle_transition_gap",
            "is_hard",
            "fold",
        )
    }
    calibration: Dict[str, Dict[str, list[np.ndarray]]] = {
        name: {"distance": [], "dispersion": []}
        for name in ("general", "hard", "correctable")
    }
    fold_audit: Dict[str, Any] = {}
    fold_dirs = sorted((backtest_root / "folds").glob("[0-9]*"), key=lambda p: int(p.name))
    if not fold_dirs:
        raise FileNotFoundError(f"No frozen backtest folds under {backtest_root}")

    for fold_dir in fold_dirs:
        fold_name = f"fold_{fold_dir.name}"
        fold_result = json.loads((fold_dir / "results.json").read_text())
        with np.load(fold_dir / "diagnostics.npz", allow_pickle=False) as bundle:
            reference_rows = bundle["reference_rows"].astype(np.int64)
            query_rows = bundle["query_rows"].astype(np.int64)
        with np.load(fold_dir / "artifacts.npz", allow_pickle=False) as bundle:
            reference_representation = bundle["reference_representation"].astype(np.float32)
            query_representation = bundle["query_representation"].astype(np.float32)
            base_prediction = bundle["query_prediction"].astype(np.float32)

        reference_x, reference_y = _fold_scaled_windows(
            train_x, train_y, reference_rows, fold_result
        )
        query_x, query_y = _fold_scaled_windows(train_x, train_y, query_rows, fold_result)
        reference_embedding, query_embedding = fit_embedding(
            reference_representation,
            query_representation,
            int(config["retrieval"]["latent_pca_dimensions"]),
            int(config["experiment"]["seed"]) + int(fold_dir.name),
        )
        scale_floor = scale_floor_from_train(
            reference_x, float(config["retrieval"]["transition_scale_floor_quantile"])
        )
        general = retrieve_memory(
            reference_x,
            reference_y,
            reference_embedding,
            train_timestamps[reference_rows],
            query_x,
            query_embedding,
            train_timestamps[query_rows],
            scale_floor,
            config["retrieval"],
        )
        base_error = sample_standardized_mae(base_prediction, query_y)
        rag_error = sample_standardized_mae(general["prediction"], query_y)
        hard, correctable = correctable_hard_mask(
            base_error,
            rag_error,
            float(config["memory"]["hard_percent"]),
            float(config["memory"]["correctable_min_gain_pct"]),
        )
        reference_transition = normalized_transitions(
            reference_x, reference_y, scale_floor
        )
        query_transition = normalized_transitions(query_x, query_y, scale_floor)
        donor_prototype = reference_transition[general["donor_rows"]].mean(axis=1)
        transition_gap = np.sqrt(
            np.mean((query_transition - donor_prototype) ** 2, axis=1)
        ).astype(np.float32)
        oof_properties["base_error"].append(base_error.astype(np.float32))
        oof_properties["latent_distance"].append(general["distance"])
        oof_properties["donor_dispersion"].append(general["dispersion"])
        oof_properties["oracle_transition_gap"].append(transition_gap)
        oof_properties["is_hard"].append(hard.astype(np.float32))
        oof_properties["fold"].append(
            np.full(query_rows.size, int(fold_dir.name), dtype=np.float32)
        )
        calibration["general"]["distance"].append(general["distance"])
        calibration["general"]["dispersion"].append(general["dispersion"])

        previous = {
            "hard": np.concatenate(hard_rows) if hard_rows else np.empty(0, np.int64),
            "correctable": (
                np.concatenate(correctable_rows)
                if correctable_rows
                else np.empty(0, np.int64)
            ),
        }
        for memory_name, global_rows in previous.items():
            available = global_rows[np.isin(global_rows, reference_rows)]
            if available.size < 2:
                continue
            positions = np.searchsorted(reference_rows, available)
            if not np.array_equal(reference_rows[positions], available):
                raise ValueError("Backtest reference rows are not sorted as expected")
            result = retrieve_memory(
                reference_x[positions],
                reference_y[positions],
                reference_embedding[positions],
                train_timestamps[available],
                query_x,
                query_embedding,
                train_timestamps[query_rows],
                scale_floor,
                config["retrieval"],
            )
            calibration[memory_name]["distance"].append(result["distance"])
            calibration[memory_name]["dispersion"].append(result["dispersion"])

        selected_hard = query_rows[hard]
        selected_correctable = query_rows[correctable]
        hard_rows.append(selected_hard)
        correctable_rows.append(selected_correctable)
        hard_rows_by_fold[fold_name] = selected_hard
        pooled_base_error.append(base_error)
        pooled_rag_error.append(rag_error)
        fold_audit[fold_name] = {
            "query_count": int(query_rows.size),
            "hard_count": int(np.count_nonzero(hard)),
            "correctable_hard_count": int(np.count_nonzero(correctable)),
            "correctable_fraction_of_hard": float(
                np.count_nonzero(correctable) / max(np.count_nonzero(hard), 1)
            ),
            "base_mae": float(np.mean(base_error)),
            "general_rag_mae": float(np.mean(rag_error)),
        }

    finalized_calibration: Dict[str, Dict[str, np.ndarray]] = {}
    for memory_name, components in calibration.items():
        if not components["distance"]:
            raise ValueError(
                f"No chronological calibration queries for {memory_name} memory; add folds"
            )
        finalized_calibration[memory_name] = {
            name: np.concatenate(values).astype(np.float32)
            for name, values in components.items()
        }
    return {
        "hard_rows": np.unique(np.concatenate(hard_rows)).astype(np.int64),
        "correctable_rows": np.unique(np.concatenate(correctable_rows)).astype(np.int64),
        "hard_rows_by_fold": hard_rows_by_fold,
        "oof_base_error": np.concatenate(pooled_base_error).astype(np.float32),
        "oof_rag_error": np.concatenate(pooled_rag_error).astype(np.float32),
        "oof_properties": {
            name: np.concatenate(values).astype(np.float32)
            for name, values in oof_properties.items()
        },
        "calibration": finalized_calibration,
        "fold_audit": fold_audit,
    }


def method_predictions(
    base: np.ndarray,
    query_x: np.ndarray,
    query_scale: np.ndarray,
    retrievals: Mapping[str, Mapping[str, np.ndarray]],
    calibration: Mapping[str, Mapping[str, np.ndarray]],
    gating: Mapping[str, Any],
) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    reliability = {
        name: reliability_from_calibration(
            retrievals[name]["distance"], retrievals[name]["dispersion"], calibration[name]
        )
        for name in ("general", "hard", "correctable")
    }
    alpha = {
        name: reliability_alpha(
            reliability[name],
            float(gating["reliability_threshold"]),
            float(gating["max_alpha"]),
        )
        for name in reliability
    }
    fixed = np.full(base.shape[0], float(gating["max_alpha"]), dtype=np.float32)
    dual_forecast, dual_reliability = dual_memory_forecast(
        retrievals["general"]["prediction"],
        retrievals["correctable"]["prediction"],
        reliability["general"],
        reliability["correctable"],
    )
    dual_alpha = reliability_alpha(
        dual_reliability,
        float(gating["reliability_threshold"]),
        float(gating["max_alpha"]),
    )
    clip_scale = float(gating["correction_clip_scale"])
    predictions = {
        "Base": np.asarray(base, dtype=np.float32),
        "General-RAG-Fixed": safe_residual_blend(
            base, retrievals["general"]["prediction"], fixed, query_scale, clip_scale
        ),
        "General-RAG-Gated": safe_residual_blend(
            base, retrievals["general"]["prediction"], alpha["general"], query_scale, clip_scale
        ),
        "Hard-Memory-RAG": safe_residual_blend(
            base, retrievals["hard"]["prediction"], alpha["hard"], query_scale, clip_scale
        ),
        "Correctable-Hard-RAG": safe_residual_blend(
            base,
            retrievals["correctable"]["prediction"],
            alpha["correctable"],
            query_scale,
            clip_scale,
        ),
        "Dual-Memory-RAG": safe_residual_blend(
            base, dual_forecast, dual_alpha, query_scale, clip_scale
        ),
    }
    alpha["dual"] = dual_alpha
    alpha["fixed"] = fixed
    return predictions, alpha


def evaluate_methods(
    predictions: Mapping[str, np.ndarray],
    target: np.ndarray,
    base_error: np.ndarray,
    oof_base_error: np.ndarray,
    block_masks: Mapping[str, np.ndarray],
    hard_percent: float,
) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    absolute_threshold = float(
        np.quantile(oof_base_error, 1.0 - float(hard_percent) / 100.0)
    )
    for block_name, block in block_masks.items():
        oracle_hard = top_percent_mask(base_error, block, float(hard_percent))
        subsets = {
            "hard_top20": oracle_hard,
            "normal_top80": block & ~oracle_hard,
            "absolute_hard": block & (base_error >= absolute_threshold),
            "all": block,
        }
        base_metrics = {
            name: subset_metrics(predictions["Base"], target, mask)
            for name, mask in subsets.items()
        }
        for method, prediction in predictions.items():
            for subset, mask in subsets.items():
                metrics = subset_metrics(prediction, target, mask)
                rows.append(
                    {
                        "block": block_name,
                        "method": method,
                        "subset": subset,
                        **metrics,
                        "mae_improvement_vs_base_pct": relative_improvement(
                            float(base_metrics[subset]["mae"]), float(metrics["mae"])
                        ),
                        "mse_improvement_vs_base_pct": relative_improvement(
                            float(base_metrics[subset]["mse"]), float(metrics["mse"])
                        ),
                    }
                )
    return rows


def property_shift_table(
    memory: Mapping[str, Any],
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    query_y: np.ndarray,
    base_error: np.ndarray,
    general_retrieval: Mapping[str, np.ndarray],
    block_masks: Mapping[str, np.ndarray],
    scale_floor: np.ndarray,
    hard_percent: float,
) -> list[Dict[str, Any]]:
    """Compare observable support and oracle transition gaps across time."""

    train_transition = normalized_transitions(train_x, train_y, scale_floor)
    query_transition = normalized_transitions(query_x, query_y, scale_floor)
    donor_prototype = train_transition[general_retrieval["donor_rows"]].mean(axis=1)
    query_gap = np.sqrt(
        np.mean((query_transition - donor_prototype) ** 2, axis=1)
    ).astype(np.float32)
    evaluation_properties = {
        "base_error": np.asarray(base_error, dtype=np.float32),
        "latent_distance": np.asarray(general_retrieval["distance"], dtype=np.float32),
        "donor_dispersion": np.asarray(
            general_retrieval["dispersion"], dtype=np.float32
        ),
        "oracle_transition_gap": query_gap,
    }
    oof = memory["oof_properties"]
    absolute_threshold = float(
        np.quantile(oof["base_error"], 1.0 - float(hard_percent) / 100.0)
    )
    periods: list[tuple[str, Mapping[str, np.ndarray], np.ndarray, np.ndarray]] = [
        (
            "train_oof",
            {name: oof[name] for name in evaluation_properties},
            np.ones(oof["base_error"].shape[0], dtype=bool),
            oof["is_hard"].astype(bool),
        )
    ]
    periods.extend(
        (
            block_name,
            evaluation_properties,
            block,
            top_percent_mask(base_error, block, float(hard_percent)),
        )
        for block_name, block in block_masks.items()
    )
    output: list[Dict[str, Any]] = []
    for period, properties, eligible, hard in periods:
        normal = eligible & ~hard
        period_error = np.asarray(properties["base_error"], dtype=np.float32)
        for property_name, values in properties.items():
            array = np.asarray(values, dtype=np.float32)
            hard_mean = float(np.mean(array[hard]))
            normal_mean = float(np.mean(array[normal]))
            output.append(
                {
                    "period": period,
                    "property": property_name,
                    "count": int(np.count_nonzero(eligible)),
                    "relative_hard_count": int(np.count_nonzero(hard)),
                    "absolute_hard_fraction": float(
                        np.mean(period_error[eligible] >= absolute_threshold)
                    ),
                    "all_mean": float(np.mean(array[eligible])),
                    "hard_mean": hard_mean,
                    "normal_mean": normal_mean,
                    "hard_normal_ratio": float(hard_mean / max(abs(normal_mean), EPS)),
                }
            )
    return output


def transfer_matrix(
    memory: Mapping[str, Any],
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_embedding: np.ndarray,
    train_timestamps: pd.DatetimeIndex,
    query_x: np.ndarray,
    query_y: np.ndarray,
    query_embedding: np.ndarray,
    query_timestamps: pd.DatetimeIndex,
    base_prediction: np.ndarray,
    query_scale: np.ndarray,
    block_masks: Mapping[str, np.ndarray],
    scale_floor: np.ndarray,
    config: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    base_error = sample_standardized_mae(base_prediction, query_y)
    output: list[Dict[str, Any]] = []
    for source_name, source_rows in memory["hard_rows_by_fold"].items():
        retrieval = retrieve_memory(
            train_x[source_rows],
            train_y[source_rows],
            train_embedding[source_rows],
            train_timestamps[source_rows],
            query_x,
            query_embedding,
            query_timestamps,
            scale_floor,
            config["retrieval"],
        )
        reliability = reliability_from_calibration(
            retrieval["distance"], retrieval["dispersion"], memory["calibration"]["hard"]
        )
        alpha = reliability_alpha(
            reliability,
            float(config["gating"]["reliability_threshold"]),
            float(config["gating"]["max_alpha"]),
        )
        prediction = safe_residual_blend(
            base_prediction,
            retrieval["prediction"],
            alpha,
            query_scale,
            float(config["gating"]["correction_clip_scale"]),
        )
        for target_name, block in block_masks.items():
            hard = top_percent_mask(
                base_error, block, float(config["memory"]["hard_percent"])
            )
            closest = top_percent_mask(
                -retrieval["distance"], block, float(config["memory"]["hard_percent"])
            )
            ranking = binary_ranking_metrics(
                hard[block], -retrieval["distance"][block]
            )
            source_base = {
                "hard": subset_metrics(base_prediction, query_y, hard),
                "normal": subset_metrics(base_prediction, query_y, block & ~hard),
                "all": subset_metrics(base_prediction, query_y, block),
            }
            source_rag = {
                "hard": subset_metrics(prediction, query_y, hard),
                "normal": subset_metrics(prediction, query_y, block & ~hard),
                "all": subset_metrics(prediction, query_y, block),
            }
            output.append(
                {
                    "source_block": source_name,
                    "target_block": target_name,
                    "source_hard_count": int(source_rows.size),
                    "target_relative_hard_fraction": float(np.mean(hard[block])),
                    **ranking,
                    "closest20_hard_enrichment": float(
                        np.mean(hard[closest]) / max(np.mean(hard[block]), EPS)
                    ),
                    "active_fraction": float(np.mean(alpha[block] > 0.0)),
                    **{
                        f"{subset}_mae_improvement_pct": relative_improvement(
                            float(source_base[subset]["mae"]),
                            float(source_rag[subset]["mae"]),
                        )
                        for subset in ("hard", "normal", "all")
                    },
                }
            )
    return output


def plot_outputs(
    method_rows: Sequence[Mapping[str, Any]],
    transfer_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    title: str,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    method_frame = pd.DataFrame(method_rows)
    overall = method_frame[
        (method_frame["block"] == "all") & (method_frame["subset"] == "all")
    ]
    figure, axis = plt.subplots(figsize=(10.5, 4.5), constrained_layout=True)
    axis.bar(
        overall["method"], overall["mae_improvement_vs_base_pct"], color="#0072b2"
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("MAE improvement vs Base (%)")
    axis.set_title(title + " — single-query inference")
    axis.tick_params(axis="x", rotation=20)
    figure.savefig(figure_dir / "method_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    transfer = pd.DataFrame(transfer_rows)
    if transfer.empty:
        return
    matrix = transfer.pivot(
        index="source_block", columns="target_block", values="hard_mae_improvement_pct"
    )
    figure, axis = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    image = axis.imshow(matrix.to_numpy(), cmap="RdBu_r", aspect="auto")
    axis.set_xticks(np.arange(matrix.shape[1]), matrix.columns)
    axis.set_yticks(np.arange(matrix.shape[0]), matrix.index)
    axis.set_xlabel("future target block")
    axis.set_ylabel("train hard-memory source block")
    axis.set_title(title + " — hard-memory transfer (%)")
    figure.colorbar(image, ax=axis, label="hard MAE improvement vs Base (%)")
    figure.savefig(figure_dir / "hard_transfer_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def prepare_evaluation(
    item: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    args = _data_args(config["datasets"][dataset_name], config)
    train_data, _ = data_provider(args, flag="train")
    split = str(config["evaluation"]["split"])
    evaluation_data, _ = data_provider(args, flag=split)
    train_x, train_y, train_starts = collect_windows(train_data)
    query_x, query_y, query_starts = collect_windows(evaluation_data)
    model, artifacts, training = load_anchor(item, train_x.shape[2], config)
    if split == "val":
        query_prediction = np.asarray(artifacts["validation_prediction"], dtype=np.float32)
        query_representation = np.asarray(
            artifacts["validation_representation"], dtype=np.float32
        )
    else:
        query_prediction, query_representation = predict_and_represent(
            model_name,
            model,
            query_x,
            int(config["training"]["eval_batch_size"]),
            int(config["retrieval"]["representation_pool_bins"]),
        )
    train_embedding, query_embedding = fit_embedding(
        np.asarray(artifacts["train_representation"], dtype=np.float32),
        query_representation,
        int(config["retrieval"]["latent_pca_dimensions"]),
        int(config["experiment"]["seed"]),
    )
    return {
        "dataset": dataset_name,
        "model": model_name,
        "train_x": train_x,
        "train_y": train_y,
        "train_starts": train_starts,
        "query_x": query_x,
        "query_y": query_y,
        "query_starts": query_starts,
        "base_prediction": query_prediction,
        "train_embedding": train_embedding,
        "query_embedding": query_embedding,
        "anchor_training": training,
    }


def run_combination(
    item: Mapping[str, Any], config: Mapping[str, Any], output_dir: Path
) -> Dict[str, Any]:
    context = prepare_evaluation(item, config)
    dataset_name = context["dataset"]
    model_name = context["model"]
    train_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name],
        context["train_starts"],
        int(config["window"]["seq_len"]),
    )
    query_timestamps = window_forecast_timestamps(
        config["datasets"][dataset_name],
        context["query_starts"],
        int(config["window"]["seq_len"]),
    )
    memory = build_oof_memory(
        context["train_x"],
        context["train_y"],
        train_timestamps,
        project_path(item["backtest_root"]) / "combinations" / dataset_name / model_name,
        config,
    )
    scale_floor = scale_floor_from_train(
        context["train_x"],
        float(config["retrieval"]["transition_scale_floor_quantile"]),
    )
    pools = {
        "general": np.arange(context["train_x"].shape[0], dtype=np.int64),
        "hard": memory["hard_rows"],
        "correctable": memory["correctable_rows"],
    }
    retrievals = {
        name: retrieve_memory(
            context["train_x"][rows],
            context["train_y"][rows],
            context["train_embedding"][rows],
            train_timestamps[rows],
            context["query_x"],
            context["query_embedding"],
            query_timestamps,
            scale_floor,
            config["retrieval"],
        )
        for name, rows in pools.items()
    }
    query_scale = np.maximum(
        context["query_x"].std(axis=1), scale_floor[None, :]
    ).astype(np.float32)
    predictions, alphas = method_predictions(
        context["base_prediction"],
        context["query_x"],
        query_scale,
        retrievals,
        memory["calibration"],
        config["gating"],
    )
    blocks = {
        "all": np.ones(context["query_x"].shape[0], dtype=bool),
        **contiguous_block_masks(
            context["query_x"].shape[0], int(config["evaluation"]["temporal_blocks"])
        ),
    }
    base_error = sample_standardized_mae(
        context["base_prediction"], context["query_y"]
    )
    method_rows = evaluate_methods(
        predictions,
        context["query_y"],
        base_error,
        memory["oof_base_error"],
        blocks,
        float(config["memory"]["hard_percent"]),
    )
    property_rows = property_shift_table(
        memory,
        context["train_x"],
        context["train_y"],
        context["query_x"],
        context["query_y"],
        base_error,
        retrievals["general"],
        {key: value for key, value in blocks.items() if key != "all"},
        scale_floor,
        float(config["memory"]["hard_percent"]),
    )
    transfer_rows = transfer_matrix(
        memory,
        context["train_x"],
        context["train_y"],
        context["train_embedding"],
        train_timestamps,
        context["query_x"],
        context["query_y"],
        context["query_embedding"],
        query_timestamps,
        context["base_prediction"],
        query_scale,
        {key: value for key, value in blocks.items() if key != "all"},
        scale_floor,
        config,
    )
    combo_dir = output_dir / "combinations" / dataset_name / model_name
    combo_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(method_rows).to_csv(combo_dir / "method_results.csv", index=False)
    pd.DataFrame(property_rows).to_csv(combo_dir / "property_shift.csv", index=False)
    pd.DataFrame(transfer_rows).to_csv(combo_dir / "transfer_matrix.csv", index=False)
    activation_rows = [
        {
            "block": block_name,
            "method": name,
            "active_fraction": float(np.mean(values[block] > 0.0)),
            "mean_alpha": float(np.mean(values[block])),
        }
        for block_name, block in blocks.items()
        for name, values in alphas.items()
    ]
    pd.DataFrame(activation_rows).to_csv(
        combo_dir / "activation_by_block.csv", index=False
    )
    np.savez_compressed(
        combo_dir / "predictions.npz",
        target=context["query_y"],
        base_error=base_error,
        **{name.lower().replace("-", "_"): value for name, value in predictions.items()},
    )
    plot_outputs(
        method_rows, transfer_rows, combo_dir, f"{dataset_name} × {model_name}"
    )
    all_rows = pd.DataFrame(method_rows)
    primary = all_rows[
        (all_rows["block"] == "all")
        & (all_rows["method"] == "Dual-Memory-RAG")
    ].set_index("subset")
    gates = config["gates"]
    checks = {
        "hard_improvement": float(primary.loc["hard_top20", "mae_improvement_vs_base_pct"])
        >= float(gates["hard_mae_improvement_min_pct"]),
        "normal_preserved": float(primary.loc["normal_top80", "mae_improvement_vs_base_pct"])
        >= -float(gates["normal_mae_harm_tolerance_pct"]),
        "overall_positive": float(primary.loc["all", "mae_improvement_vs_base_pct"])
        > float(gates["overall_mae_improvement_min_pct"]),
    }
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "split": str(config["evaluation"]["split"]),
        "memory": {
            "hard_count": int(memory["hard_rows"].size),
            "correctable_hard_count": int(memory["correctable_rows"].size),
            "correctable_fraction": float(
                memory["correctable_rows"].size / max(memory["hard_rows"].size, 1)
            ),
            "folds": memory["fold_audit"],
        },
        "activation": activation_rows,
        "gate": {
            "checks": checks,
            "passed": bool(all(checks.values())),
        },
        "labels_used_for_retrieval_or_gating": False,
        "test_accessed": str(config["evaluation"]["split"]) == "test",
    }
    write_json(combo_dir / "summary.json", result)
    return result


def dry_run_summary(config: Mapping[str, Any], config_hash: str) -> Dict[str, Any]:
    return {
        "status": "PLAN_ONLY_NOT_EXECUTED",
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "evaluation_split": config["evaluation"]["split"],
        "combinations": [
            f"{item['dataset']}::{item['model']}" for item in config["combinations"]
        ],
        "methods": METHODS,
        "guards": {
            "execute_required": True,
            "test_requires_allow_test_labels": True,
        },
        "planned_outputs": (
            "summary.json, method_results.csv, property_shift.csv, transfer_matrix.csv, "
            "activation_by_block.csv, predictions.npz, figures/"
        ),
    }


def main() -> None:
    cli = parse_args()
    config, config_hash = load_config(cli.config)
    validate_config(config)
    if not cli.execute:
        print(json.dumps(dry_run_summary(config, config_hash), ensure_ascii=False, indent=2))
        print("\nNo dataset, model, validation label, or test label was loaded.")
        return
    split = str(config["evaluation"]["split"])
    if split == "test" and not cli.allow_test_labels:
        raise PermissionError(
            "Test evaluation is locked. Freeze the protocol and add --allow-test-labels."
        )
    load_runtime_dependencies()
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_dir = (
        project_path(config["output"]["root"])
        / str(config["experiment"]["id"])
        / config_hash
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resolved_config.json", config)
    combinations: Dict[str, Any] = {}
    for item in config["combinations"]:
        key = f"{item['dataset']}::{item['model']}"
        print(f"Running frozen protocol: {key}", flush=True)
        combinations[key] = run_combination(item, config, output_dir)
    required = int(config["gates"]["required_combination_passes"])
    passes = sum(result["gate"]["passed"] for result in combinations.values())
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "split": split,
            "methods": METHODS,
            "parameter_updates": 0,
            "labels_used_for_retrieval_or_gating": False,
            "test_accessed": split == "test",
        },
        "combinations": combinations,
        "project_gate": {
            "passed_combinations": int(passes),
            "required_combinations": required,
            "passed": bool(passes >= required),
        },
    }
    write_json(output_dir / "summary.json", summary)
    print(f"Summary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
