#!/usr/bin/env python3
"""Fill controlled holes from unlabeled target histories with forecast-reranked RAG.

The histories of removed training windows are exposed as an unlabeled target
pool; their futures remain hidden from retrieval and pseudo-label construction.
Their stored futures are used only for offline method selection. The original
validation split remains independent and is the sole downstream evaluation.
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
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from tools.run_model_conditioned_gap_poc import (
    MODEL_NAMES,
    _data_args,
    _load_run,
    _predict,
    _save_run,
    _train,
)
from tools.run_target_centered_rag_optimization import (
    candidate_pseudo_labels,
    confirmation_metrics,
    nearest_mean_distance,
    weighted_retrieval_targets,
)
from tools.tail_synthesis_utils import causal_topk_neighbors, collect_windows


EPS = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled target-centered RAG optimization")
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


def forecast_consistency_rerank(
    query_x: np.ndarray,
    query_prediction: np.ndarray,
    train_x: np.ndarray,
    train_prediction: np.ndarray,
    structural_neighbors: np.ndarray,
    topk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rerank structural neighbors by aligned model-forecast agreement."""

    reranked = np.full((query_x.shape[0], int(topk)), -1, dtype=np.int64)
    distances = np.full((query_x.shape[0], int(topk)), np.inf, dtype=np.float32)
    for row in range(query_x.shape[0]):
        candidates = structural_neighbors[row]
        candidates = candidates[candidates >= 0]
        if candidates.size == 0:
            continue
        query = query_x[row]
        query_mean = query.mean(axis=0, keepdims=True)
        query_std = np.clip(query.std(axis=0, keepdims=True), 1.0e-6, None)
        histories = train_x[candidates]
        means = histories.mean(axis=1, keepdims=True)
        stds = np.clip(histories.std(axis=1, keepdims=True), 1.0e-6, None)
        aligned_prediction = (
            (train_prediction[candidates] - means) / stds * query_std[None, :, :]
            + query_mean[None, :, :]
        )
        forecast_distance = np.mean(
            np.abs((aligned_prediction - query_prediction[row][None, :, :]) / query_std[None, :, :]),
            axis=(1, 2),
        )
        order = np.argsort(forecast_distance)[: int(topk)]
        reranked[row, : order.size] = candidates[order]
        distances[row, : order.size] = forecast_distance[order]
    return reranked, distances


def validation_metrics(prediction: np.ndarray, true: np.ndarray, hole_mask: np.ndarray) -> Dict[str, float | int]:
    all_rows = np.ones(true.shape[0], dtype=bool)
    return confirmation_metrics(prediction, true, all_rows, hole_mask)


def plot_optimization_summary(results: Mapping[str, Any], output_dir: Path) -> None:
    """Show the offline signal and its downstream conversion side by side."""

    model_names = list(results["models"])
    positions = np.arange(len(model_names), dtype=np.float32)
    width = 0.34
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    label_gain = [
        100.0
        * max(
            item["relative_improvement_vs_model"]
            for item in results["models"][name]["selection"]["candidate_metrics"].values()
        )
        for name in model_names
    ]
    coverage = [
        100.0 * results["models"][name]["selection"]["oracle_coverage_recovery"]
        for name in model_names
    ]
    label_gate = 100.0 * float(results.get("offline_gates", {}).get("min_pseudo_label_improvement", 0.02))
    coverage_gate = 100.0 * float(results.get("offline_gates", {}).get("min_oracle_coverage_recovery", 0.50))
    # Older result files do not copy the configuration gates into the summary.
    label_gate = label_gate or 2.0
    coverage_gate = coverage_gate or 50.0
    axes[0].bar(
        positions - width / 2,
        np.asarray(label_gain) / label_gate,
        width,
        label="pseudo-label quality / gate",
    )
    axes[0].bar(
        positions + width / 2,
        np.asarray(coverage) / coverage_gate,
        width,
        label="coverage recovery / gate",
    )
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(positions, model_names)
    axes[0].set_ylabel("multiple of required threshold")
    axes[0].set_title("Offline gates pass")
    axes[0].legend(fontsize=8)

    groups = ("Full", "Gap", "Replay", "Controlled-Target-RAG")
    colors = ("#4c78a8", "#e45756", "#72b7b2", "#f2cf5b")
    if all(groups[-1] in results["models"][name].get("validation", {}) for name in model_names):
        inner_width = 0.18
        offsets = (np.arange(len(groups)) - (len(groups) - 1) / 2) * inner_width
        for offset, group, color in zip(offsets, groups, colors):
            values = [results["models"][name]["validation"][group]["hole_mae"] for name in model_names]
            axes[1].bar(positions + offset, values, inner_width, label=group, color=color)
        axes[1].set_xticks(positions, model_names)
        axes[1].set_ylabel("validation hole MAE (lower is better)")
        axes[1].set_title("Offline gain does not transfer fully")
        axes[1].legend(fontsize=8)
        all_values = [
            results["models"][name]["validation"][group]["hole_mae"]
            for name in model_names
            for group in groups
        ]
        padding = max(0.002, 0.12 * (max(all_values) - min(all_values)))
        axes[1].set_ylim(min(all_values) - padding, max(all_values) + padding)
    else:
        axes[1].text(0.5, 0.5, "Training not run", ha="center", va="center")
        axes[1].set_axis_off()

    figure.tight_layout()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_dir / "controlled_target_rag_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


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
    validation_x, validation_y, _ = collect_windows(validation_data)
    atlas = np.load(base_dir / "atlas.npz")
    gap_mask = atlas["gap_mask"].astype(bool)
    removed_mask = ~gap_mask
    train_coordinates = atlas["train_coordinates"]
    validation_coordinates = atlas["validation_coordinates"]
    validation_clusters = atlas["validation_clusters"]
    selected_clusters = atlas["selected_clusters"]
    hole_mask = np.isin(validation_clusters, selected_clusters)
    gap_x, gap_y, gap_starts = train_x[gap_mask], train_y[gap_mask], train_starts[gap_mask]
    target_x, target_true_y, target_starts = (
        train_x[removed_mask],
        train_y[removed_mask],
        train_starts[removed_mask],
    )
    gap_coordinates = train_coordinates[gap_mask]
    target_coordinates = train_coordinates[removed_mask]

    structural_neighbors, _ = causal_topk_neighbors(
        gap_coordinates,
        target_coordinates,
        gap_starts,
        target_starts,
        window_span=int(base_config["window"]["seq_len"] + base_config["window"]["pred_len"]),
        topk=int(config["retrieval"]["structural_pool"]),
    )
    coverage_before = float(
        np.mean(nearest_mean_distance(gap_coordinates, validation_coordinates[hole_mask], int(base_config["atlas"]["knn"])))
    )
    coverage_oracle = float(
        np.mean(nearest_mean_distance(train_coordinates, validation_coordinates[hole_mask], int(base_config["atlas"]["knn"])))
    )

    results: Dict[str, Any] = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "test_accessed": False,
        "offline_gates": dict(config["offline_gates"]),
        "validation_gates": dict(config["validation_gates"]),
        "target_pool": {
            "source": "histories of controlled removed train windows; futures hidden from construction",
            "count": int(target_x.shape[0]),
            "coverage_before": coverage_before,
            "coverage_oracle_real_addback": coverage_oracle,
            "oracle_absolute_gain": (coverage_before - coverage_oracle) / coverage_before,
        },
        "models": {},
    }

    for model_name in MODEL_NAMES:
        print(f"\n=== controlled target RAG: {model_name} ===", flush=True)
        run_root = base_dir / "runs" / model_name
        gap_model, gap_validation_prediction, _, _ = _load_run(
            run_root / "Gap", model_name, base_config, train_x.shape[2]
        )
        full_prediction = np.load(run_root / "Full" / "predictions.npz")["validation"]
        replay_prediction = np.load(run_root / "Replay" / "predictions.npz")["validation"]
        gap_train_prediction = _predict(gap_model, gap_x, int(base_config["training"]["eval_batch_size"]))
        target_prediction = _predict(gap_model, target_x, int(base_config["training"]["eval_batch_size"]))
        reranked_rows, reranked_distances = forecast_consistency_rerank(
            target_x,
            target_prediction,
            gap_x,
            gap_train_prediction,
            structural_neighbors,
            int(config["retrieval"]["rerank_topk"]),
        )
        targets = weighted_retrieval_targets(
            target_x,
            target_prediction,
            gap_x,
            gap_y,
            gap_y - gap_train_prediction,
            reranked_rows,
            reranked_distances,
        )
        mean_forecast_distance = np.mean(reranked_distances, axis=1)
        finite = np.isfinite(mean_forecast_distance)
        quality_threshold = float(
            np.quantile(mean_forecast_distance[finite], float(config["selection"]["forecast_consistency_quantile"]))
        )
        selected_rows = np.flatnonzero(finite & (mean_forecast_distance <= quality_threshold))
        candidates = candidate_pseudo_labels(
            target_prediction,
            targets["retrieval_future"],
            targets["residual_correction"],
            [float(value) for value in config["retrieval"]["beta_grid"]],
        )
        baseline_mae = float(np.mean(np.abs(target_prediction[selected_rows] - target_true_y[selected_rows])))
        candidate_metrics: Dict[str, Any] = {}
        for name, prediction in candidates.items():
            mae = float(np.mean(np.abs(prediction[selected_rows] - target_true_y[selected_rows])))
            candidate_metrics[name] = {
                "diagnostic_target_mae": mae,
                "relative_improvement_vs_model": (baseline_mae - mae) / baseline_mae,
            }
        selected_name = max(
            candidate_metrics,
            key=lambda name: candidate_metrics[name]["relative_improvement_vs_model"],
        )
        pseudo_y = candidates[selected_name][selected_rows].astype(np.float32)

        augmented_coordinates = np.concatenate([gap_coordinates, target_coordinates[selected_rows]], axis=0)
        coverage_after = float(
            np.mean(
                nearest_mean_distance(
                    augmented_coordinates,
                    validation_coordinates[hole_mask],
                    int(base_config["atlas"]["knn"]),
                )
            )
        )
        oracle_denominator = max(coverage_before - coverage_oracle, EPS)
        oracle_coverage_recovery = (coverage_before - coverage_after) / oracle_denominator
        best_label_improvement = float(candidate_metrics[selected_name]["relative_improvement_vs_model"])
        offline_pass = bool(
            best_label_improvement >= float(config["offline_gates"]["min_pseudo_label_improvement"])
            and oracle_coverage_recovery >= float(config["offline_gates"]["min_oracle_coverage_recovery"])
        )
        model_result: Dict[str, Any] = {
            "selection": {
                "structural_pool": int(config["retrieval"]["structural_pool"]),
                "forecast_rerank_topk": int(config["retrieval"]["rerank_topk"]),
                "quality_quantile": float(config["selection"]["forecast_consistency_quantile"]),
                "quality_threshold": quality_threshold,
                "selected": int(selected_rows.size),
                "selected_name": selected_name,
                "diagnostic_model_mae": baseline_mae,
                "candidate_metrics": candidate_metrics,
                "coverage_after": coverage_after,
                "absolute_coverage_gain": (coverage_before - coverage_after) / coverage_before,
                "oracle_coverage_recovery": oracle_coverage_recovery,
                "offline_gate_pass": offline_pass,
            },
            "validation": {
                "Full": validation_metrics(full_prediction, validation_y, hole_mask),
                "Gap": validation_metrics(gap_validation_prediction, validation_y, hole_mask),
                "Replay": validation_metrics(replay_prediction, validation_y, hole_mask),
            },
        }
        np.savez_compressed(
            output_dir / f"{model_name.lower()}_controlled_targets.npz",
            selected_rows=selected_rows,
            histories=target_x[selected_rows],
            pseudo_futures=pseudo_y,
            true_futures_diagnostic=target_true_y[selected_rows],
            forecast_consistency=mean_forecast_distance[selected_rows],
        )

        if cli.stage == "all" and offline_pass:
            target_run = output_dir / "runs" / model_name / "Controlled-Target-RAG"
            complete = all((target_run / name).exists() for name in ("checkpoint.pth", "predictions.npz", "training.json"))
            if complete and not cli.force:
                _, target_validation_prediction, _, target_training = _load_run(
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
                    auxiliary_x=target_x[selected_rows],
                    auxiliary_y=pseudo_y,
                )
                _save_run(target_run, *trained)
                _, target_validation_prediction, _, target_training = trained
            target_metrics = validation_metrics(target_validation_prediction, validation_y, hole_mask)
            model_result["validation"]["Controlled-Target-RAG"] = target_metrics
            full_hole = model_result["validation"]["Full"]["hole_mae"]
            gap_hole = model_result["validation"]["Gap"]["hole_mae"]
            replay_hole = model_result["validation"]["Replay"]["hole_mae"]
            target_hole = target_metrics["hole_mae"]
            recovery = (gap_hole - target_hole) / max(gap_hole - full_hole, EPS)
            replay_relative = (replay_hole - target_hole) / replay_hole
            overall_degradation = (
                target_metrics["overall_mae"] - model_result["validation"]["Gap"]["overall_mae"]
            ) / model_result["validation"]["Gap"]["overall_mae"]
            validation_gates = {
                "recovery_fraction": recovery,
                "relative_improvement_vs_replay": replay_relative,
                "overall_relative_degradation_vs_gap": overall_degradation,
                "pass_recovery": bool(recovery >= float(config["validation_gates"]["min_recovery_fraction"])),
                "pass_replay": bool(replay_relative >= float(config["validation_gates"]["min_replay_relative_improvement"])),
                "pass_overall": bool(overall_degradation <= float(config["validation_gates"]["max_overall_mae_degradation"])),
            }
            validation_gates["pass"] = bool(
                validation_gates["pass_recovery"]
                and validation_gates["pass_replay"]
                and validation_gates["pass_overall"]
            )
            model_result["training"] = target_training
            model_result["validation_gates"] = validation_gates
        results["models"][model_name] = model_result
        _write_json(output_dir / "summary.json", results)
        print(json.dumps(_json_ready(model_result["selection"]), ensure_ascii=False, indent=2), flush=True)

    results["decision"] = {
        "all_offline_gates_pass": bool(
            all(results["models"][name]["selection"]["offline_gate_pass"] for name in MODEL_NAMES)
        ),
        "all_validation_gates_pass": bool(
            all(results["models"][name].get("validation_gates", {}).get("pass", False) for name in MODEL_NAMES)
        ),
    }
    _write_json(output_dir / "summary.json", results)
    plot_optimization_summary(results, output_dir)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
