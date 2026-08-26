#!/usr/bin/env python3
"""Optimize the POC with target-centered retrieval pseudo-label completion.

This runner reuses the frozen Full/Gap/Replay artifacts. It uses only histories
from the first validation time block to select target queries and synthesize
labels, while a later confirmation block remains untouched. Validation futures
in the development block are used only to choose between pre-registered scalar
blends; they are never used to construct a pseudo-label or train a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch
import yaml
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_model_conditioned_gap_poc import (
    GROUPS,
    MODEL_NAMES,
    _data_args,
    _load_run,
    _predict,
    _train,
)
from tools.tail_synthesis_utils import causal_topk_neighbors, collect_windows, sample_errors


EPS = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run target-centered RAG optimization")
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


def _load_yaml(path: Path) -> tuple[Dict[str, Any], str]:
    raw = path.expanduser().resolve().read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("Optimization config must be a mapping")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def temporal_masks(count: int, development_fraction: float, embargo: int) -> Dict[str, np.ndarray]:
    """Return disjoint chronological development and confirmation masks."""

    split = int(round(int(count) * float(development_fraction)))
    left = int(embargo) // 2
    right = int(embargo) - left
    development_end = split - left
    confirmation_start = split + right
    if development_end < 100 or count - confirmation_start < 100:
        raise ValueError("Development/confirmation blocks are too small after embargo")
    development = np.zeros(int(count), dtype=bool)
    confirmation = np.zeros(int(count), dtype=bool)
    development[:development_end] = True
    confirmation[confirmation_start:] = True
    return {"development": development, "confirmation": confirmation}


def rank01(values: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    mask = np.asarray(eligible, dtype=bool) & np.isfinite(array)
    result = np.zeros(array.size, dtype=np.float32)
    count = int(np.count_nonzero(mask))
    if count == 1:
        result[mask] = 1.0
    elif count > 1:
        result[mask] = ((rankdata(array[mask], method="average") - 1.0) / (count - 1.0)).astype(np.float32)
    return result


def nearest_mean_distance(reference: np.ndarray, query: np.ndarray, neighbors: int) -> np.ndarray:
    k = min(max(1, int(neighbors)), reference.shape[0])
    distances, _ = NearestNeighbors(n_neighbors=k).fit(reference).kneighbors(query)
    return distances.mean(axis=1).astype(np.float32)


def weighted_retrieval_targets(
    query_x: np.ndarray,
    query_prediction: np.ndarray,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_residual: np.ndarray,
    neighbor_rows: np.ndarray,
    neighbor_distances: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return weighted aligned futures and model-residual corrections."""

    count = query_x.shape[0]
    future_shape = query_prediction.shape[1:]
    retrieval_future = np.full((count, *future_shape), np.nan, dtype=np.float32)
    residual_correction = np.full((count, *future_shape), np.nan, dtype=np.float32)
    residual_spread = np.full(count, np.nan, dtype=np.float32)
    neighbor_count = np.zeros(count, dtype=np.int64)
    correction_norm = np.full(count, np.nan, dtype=np.float32)

    for row in range(count):
        indices = neighbor_rows[row]
        distances = neighbor_distances[row]
        valid = (indices >= 0) & np.isfinite(distances)
        indices = indices[valid]
        distances = distances[valid]
        if indices.size == 0:
            continue
        q = query_x[row]
        q_mean = q.mean(axis=0, keepdims=True)
        q_std = np.clip(q.std(axis=0, keepdims=True), 1.0e-6, None)
        histories = train_x[indices]
        futures = train_y[indices]
        residuals = train_residual[indices]
        means = histories.mean(axis=1, keepdims=True)
        stds = np.clip(histories.std(axis=1, keepdims=True), 1.0e-6, None)
        aligned_future = (futures - means) / stds * q_std[None, :, :] + q_mean[None, :, :]
        aligned_residual = residuals * (q_std[None, :, :] / stds)
        temperature = max(float(np.median(distances)), 1.0e-6)
        weights = np.exp(-distances / temperature)
        weights = weights / np.sum(weights)
        retrieval = np.sum(weights[:, None, None] * aligned_future, axis=0)
        correction = np.sum(weights[:, None, None] * aligned_residual, axis=0)
        spread = np.sum(
            weights * np.mean(np.abs((aligned_residual - correction[None, :, :]) / q_std[None, :, :]), axis=(1, 2))
        )
        retrieval_future[row] = retrieval
        residual_correction[row] = correction
        residual_spread[row] = float(spread)
        correction_norm[row] = float(np.mean(np.abs(correction / q_std)))
        neighbor_count[row] = indices.size
    return {
        "retrieval_future": retrieval_future,
        "residual_correction": residual_correction,
        "residual_spread": residual_spread,
        "correction_norm": correction_norm,
        "neighbor_count": neighbor_count,
    }


def choose_target_queries(
    score: np.ndarray,
    base_eligible: np.ndarray,
    residual_spread: np.ndarray,
    correction_norm: np.ndarray,
    neighbor_count: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, Dict[str, float]]:
    retrieval = config["retrieval"]
    eligible = np.asarray(base_eligible, dtype=bool) & (neighbor_count >= int(retrieval["min_neighbors"]))
    finite = eligible & np.isfinite(residual_spread) & np.isfinite(correction_norm)
    if not np.any(finite):
        raise RuntimeError("No development queries have valid causal retrieval targets")
    spread_threshold = float(np.quantile(residual_spread[finite], float(retrieval["consensus_quantile"])))
    correction_threshold = float(np.quantile(correction_norm[finite], float(retrieval["correction_norm_quantile"])))
    eligible = finite & (residual_spread <= spread_threshold) & (correction_norm <= correction_threshold)
    rows = np.flatnonzero(eligible)
    budget = min(int(config["selection"]["budget"]), rows.size)
    chosen = rows[np.argsort(score[rows])[-budget:]]
    return np.sort(chosen), {
        "spread_threshold": spread_threshold,
        "correction_norm_threshold": correction_threshold,
        "eligible_before_quality_filter": int(np.count_nonzero(finite)),
        "eligible_after_quality_filter": int(rows.size),
        "selected": int(chosen.size),
    }


def candidate_pseudo_labels(
    query_prediction: np.ndarray,
    retrieval_future: np.ndarray,
    residual_correction: np.ndarray,
    betas: list[float],
) -> Dict[str, np.ndarray]:
    candidates: Dict[str, np.ndarray] = {}
    for beta in betas:
        candidates[f"residual_beta_{beta:.2f}"] = query_prediction + float(beta) * residual_correction
        candidates[f"future_beta_{beta:.2f}"] = (
            (1.0 - float(beta)) * query_prediction + float(beta) * retrieval_future
        )
    return candidates


def confirmation_metrics(
    prediction: np.ndarray,
    true: np.ndarray,
    confirmation: np.ndarray,
    hole_mask: np.ndarray,
) -> Dict[str, float | int]:
    error = sample_errors(prediction, true)["mae"]
    overall_rows = np.asarray(confirmation, dtype=bool)
    hole_rows = overall_rows & np.asarray(hole_mask, dtype=bool)
    return {
        "overall_mae": float(np.mean(error[overall_rows])),
        "hole_mae": float(np.mean(error[hole_rows])),
        "overall_count": int(np.count_nonzero(overall_rows)),
        "hole_count": int(np.count_nonzero(hole_rows)),
    }


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_yaml(cli.config)
    base_dir = _project_path(config["experiment"]["base_experiment_dir"])
    base_config = json.loads((base_dir / "resolved_config.json").read_text())
    torch.set_num_threads(int(base_config["training"].get("torch_num_threads", 4)))
    output_dir = _project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)

    args = _data_args(base_config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, train_starts = collect_windows(train_data)
    validation_x, validation_y, validation_starts = collect_windows(validation_data)
    atlas = np.load(base_dir / "atlas.npz")
    train_coordinates = atlas["train_coordinates"]
    validation_coordinates = atlas["validation_coordinates"]
    validation_clusters = atlas["validation_clusters"]
    selected_clusters = atlas["selected_clusters"]
    gap_mask = atlas["gap_mask"].astype(bool)
    gap_x, gap_y, gap_starts = train_x[gap_mask], train_y[gap_mask], train_starts[gap_mask]
    gap_coordinates = train_coordinates[gap_mask]

    split_masks = temporal_masks(
        validation_x.shape[0],
        float(config["split"]["development_fraction"]),
        int(config["split"]["embargo_windows"]),
    )
    development = split_masks["development"]
    confirmation = split_masks["confirmation"]
    hole_mask = np.isin(validation_clusters, selected_clusters)
    development_holes = development & hole_mask
    confirmation_holes = confirmation & hole_mask
    if np.count_nonzero(development_holes) < 100 or np.count_nonzero(confirmation_holes) < 100:
        raise RuntimeError("Too few hole-region histories after chronological split")

    split_summary = {
        "development": int(np.count_nonzero(development)),
        "embargo": int(np.count_nonzero(~development & ~confirmation)),
        "confirmation": int(np.count_nonzero(confirmation)),
        "development_holes": int(np.count_nonzero(development_holes)),
        "confirmation_holes": int(np.count_nonzero(confirmation_holes)),
    }
    results: Dict[str, Any] = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "test_accessed": False,
        "split": split_summary,
        "models": {},
    }

    for model_name in MODEL_NAMES:
        print(f"\n=== offline target-label analysis: {model_name} ===", flush=True)
        run_root = base_dir / "runs" / model_name
        gap_model, gap_validation_prediction, gap_snapshots, gap_training = _load_run(
            run_root / "Gap", model_name, base_config, train_x.shape[2]
        )
        full_prediction = np.load(run_root / "Full" / "predictions.npz")["validation"]
        replay_prediction = np.load(run_root / "Replay" / "predictions.npz")["validation"]
        gap_train_prediction = _predict(gap_model, gap_x, int(base_config["training"]["eval_batch_size"]))
        train_residual = gap_y - gap_train_prediction

        coverage = nearest_mean_distance(gap_coordinates, validation_coordinates, int(base_config["atlas"]["knn"]))
        snapshot_count = int(config["selection"]["use_late_snapshots"])
        late_snapshots = gap_snapshots[-snapshot_count:]
        history_scale = np.mean(np.std(validation_x, axis=1), axis=1)
        late_drift = np.mean(np.std(late_snapshots, axis=0), axis=(1, 2)) / np.clip(history_scale, 1.0e-4, None)
        base_eligible = development_holes
        score = rank01(coverage, base_eligible) * rank01(late_drift, base_eligible)

        neighbor_rows, neighbor_distances = causal_topk_neighbors(
            gap_coordinates,
            validation_coordinates,
            gap_starts,
            validation_starts,
            window_span=int(base_config["window"]["seq_len"] + base_config["window"]["pred_len"]),
            topk=int(config["retrieval"]["topk"]),
        )
        targets = weighted_retrieval_targets(
            validation_x,
            gap_validation_prediction,
            gap_x,
            gap_y,
            train_residual,
            neighbor_rows,
            neighbor_distances,
        )
        selected_rows, quality = choose_target_queries(
            score,
            base_eligible,
            targets["residual_spread"],
            targets["correction_norm"],
            targets["neighbor_count"],
            config,
        )
        betas = [float(value) for value in config["retrieval"]["beta_grid"]]
        candidates = candidate_pseudo_labels(
            gap_validation_prediction,
            targets["retrieval_future"],
            targets["residual_correction"],
            betas,
        )
        baseline_dev_mae = float(np.mean(np.abs(gap_validation_prediction[selected_rows] - validation_y[selected_rows])))
        candidate_metrics: Dict[str, Any] = {}
        for name, prediction in candidates.items():
            mae = float(np.mean(np.abs(prediction[selected_rows] - validation_y[selected_rows])))
            candidate_metrics[name] = {
                "development_pseudo_label_mae": mae,
                "relative_improvement_vs_model": (baseline_dev_mae - mae) / baseline_dev_mae,
            }
        selected_name = max(
            candidate_metrics,
            key=lambda name: candidate_metrics[name]["relative_improvement_vs_model"],
        )
        pseudo_y = candidates[selected_name][selected_rows].astype(np.float32)

        before = nearest_mean_distance(
            gap_coordinates,
            validation_coordinates[confirmation_holes],
            int(base_config["atlas"]["knn"]),
        )
        augmented_coordinates = np.concatenate([gap_coordinates, validation_coordinates[selected_rows]], axis=0)
        after = nearest_mean_distance(
            augmented_coordinates,
            validation_coordinates[confirmation_holes],
            int(base_config["atlas"]["knn"]),
        )
        coverage_gain = float((np.mean(before) - np.mean(after)) / max(float(np.mean(before)), EPS))
        best_improvement = float(candidate_metrics[selected_name]["relative_improvement_vs_model"])
        offline_pass = bool(
            best_improvement >= float(config["offline_gates"]["min_pseudo_label_improvement"])
            and coverage_gain >= float(config["offline_gates"]["min_confirmation_coverage_gain"])
        )
        model_result: Dict[str, Any] = {
            "selection": {
                **quality,
                "selected_name": selected_name,
                "development_model_mae": baseline_dev_mae,
                "candidate_metrics": candidate_metrics,
                "confirmation_coverage_before": float(np.mean(before)),
                "confirmation_coverage_after": float(np.mean(after)),
                "confirmation_coverage_gain": coverage_gain,
                "offline_gate_pass": offline_pass,
            },
            "confirmation": {
                "Full": confirmation_metrics(full_prediction, validation_y, confirmation, hole_mask),
                "Gap": confirmation_metrics(gap_validation_prediction, validation_y, confirmation, hole_mask),
                "Replay": confirmation_metrics(replay_prediction, validation_y, confirmation, hole_mask),
            },
            "base_gap_training": gap_training,
        }
        np.savez_compressed(
            output_dir / f"{model_name.lower()}_target_labels.npz",
            selected_rows=selected_rows,
            histories=validation_x[selected_rows],
            pseudo_futures=pseudo_y,
            score=score[selected_rows],
        )

        if cli.stage == "all" and offline_pass:
            target_run = output_dir / "runs" / model_name / "Target-RAG"
            complete = all((target_run / name).exists() for name in ("checkpoint.pth", "predictions.npz", "training.json"))
            if complete and not cli.force:
                _, target_prediction, _, target_training = _load_run(
                    target_run, model_name, base_config, train_x.shape[2]
                )
            else:
                trained = _train(
                    model_name,
                    gap_x,
                    gap_y,
                    validation_x,
                    base_config,
                    int(config["experiment"]["seed"]),
                    capture_snapshots=False,
                    auxiliary_x=validation_x[selected_rows],
                    auxiliary_y=pseudo_y,
                )
                from tools.run_model_conditioned_gap_poc import _save_run

                _save_run(target_run, *trained)
                _, target_prediction, _, target_training = trained
            target_metrics = confirmation_metrics(target_prediction, validation_y, confirmation, hole_mask)
            model_result["confirmation"]["Target-RAG"] = target_metrics
            full_hole = model_result["confirmation"]["Full"]["hole_mae"]
            gap_hole = model_result["confirmation"]["Gap"]["hole_mae"]
            replay_hole = model_result["confirmation"]["Replay"]["hole_mae"]
            target_hole = target_metrics["hole_mae"]
            recovery = (gap_hole - target_hole) / max(gap_hole - full_hole, EPS)
            replay_relative = (replay_hole - target_hole) / replay_hole
            overall_degradation = (
                target_metrics["overall_mae"] - model_result["confirmation"]["Gap"]["overall_mae"]
            ) / model_result["confirmation"]["Gap"]["overall_mae"]
            model_result["training"] = target_training
            model_result["confirmation_gates"] = {
                "recovery_fraction": recovery,
                "relative_improvement_vs_replay": replay_relative,
                "overall_relative_degradation_vs_gap": overall_degradation,
                "pass_recovery": bool(recovery >= float(config["confirmation_gates"]["min_recovery_fraction"])),
                "pass_replay": bool(replay_relative >= float(config["confirmation_gates"]["min_replay_relative_improvement"])),
                "pass_overall": bool(overall_degradation <= float(config["confirmation_gates"]["max_overall_mae_degradation"])),
            }
            model_result["confirmation_gates"]["pass"] = bool(
                model_result["confirmation_gates"]["pass_recovery"]
                and model_result["confirmation_gates"]["pass_replay"]
                and model_result["confirmation_gates"]["pass_overall"]
            )
        results["models"][model_name] = model_result
        _write_json(output_dir / "summary.json", results)
        print(json.dumps(_json_ready(model_result["selection"]), ensure_ascii=False, indent=2), flush=True)

    trained_models = [name for name in MODEL_NAMES if "Target-RAG" in results["models"][name]["confirmation"]]
    results["decision"] = {
        "trained_models": trained_models,
        "all_offline_gates_pass": bool(all(results["models"][name]["selection"]["offline_gate_pass"] for name in MODEL_NAMES)),
        "all_confirmation_gates_pass": bool(
            trained_models
            and len(trained_models) == len(MODEL_NAMES)
            and all(results["models"][name].get("confirmation_gates", {}).get("pass", False) for name in MODEL_NAMES)
        ),
    }
    _write_json(output_dir / "summary.json", results)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
