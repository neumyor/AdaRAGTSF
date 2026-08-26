#!/usr/bin/env python3
"""Causal routing between a full-data Base and a RAG-synthetic specialist.

Only validation development features calibrate the fixed streaming risk score.
Confirmation labels are used after every prediction has been constructed.  The
test split is never constructed or read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.run_model_conditioned_transition_rag import top_percent_mask


METHODS = (
    "Base",
    "Specialist",
    "HardReal-Global-Soft",
    "HardReal-StreamingRisk-Soft",
    "Global-Soft",
    "BatchRisk-Soft",
    "StreamingRisk-HardSwitch",
    "StreamingRisk-Soft",
    "CausalDayEMA-Soft",
    "TemporalHysteresis-Soft",
)
EPS = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hard specialist routing POC")
    parser.add_argument("--config", required=True, type=Path)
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
    path.write_text(json.dumps(json_ready(dict(payload)), ensure_ascii=False, indent=2) + "\n")


def empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(reference, dtype=np.float64))
    return (
        np.searchsorted(ordered, np.asarray(values, dtype=np.float64), side="right")
        / max(ordered.size, 1)
    ).astype(np.float32)


def development_calibrated_risk(
    components: list[np.ndarray], development_mask: np.ndarray
) -> np.ndarray:
    mask = np.asarray(development_mask, dtype=bool)
    ranks = [empirical_percentile(values, values[mask]) for values in components]
    return np.prod(np.maximum(np.stack(ranks), EPS), axis=0) ** (1.0 / len(ranks))


def causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    output = np.empty_like(source)
    weight = 2.0 / (max(int(span), 1) + 1.0)
    output[0] = source[0]
    for index in range(1, source.size):
        output[index] = weight * source[index] + (1.0 - weight) * output[index - 1]
    return output.astype(np.float32)


def hysteresis_gate(values: np.ndarray, on: float, off: float) -> np.ndarray:
    if float(off) > float(on):
        raise ValueError("Hysteresis off threshold must not exceed on threshold")
    output = np.zeros(np.asarray(values).shape[0], dtype=bool)
    active = False
    for index, value in enumerate(np.asarray(values, dtype=np.float64)):
        if active and value < float(off):
            active = False
        elif not active and value >= float(on):
            active = True
        output[index] = active
    return output


def route_prediction(
    base: np.ndarray,
    specialist: np.ndarray,
    gate: np.ndarray,
    alpha: float,
) -> np.ndarray:
    output = np.asarray(base, dtype=np.float32).copy()
    selected = np.asarray(gate, dtype=bool)
    output[selected] = (
        output[selected] + float(alpha) * (np.asarray(specialist)[selected] - output[selected])
    )
    return output


def forecast_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, float | int]]:
    delta = np.asarray(prediction) - np.asarray(target)
    output: Dict[str, Dict[str, float | int]] = {}
    for name, mask in masks.items():
        selected = np.asarray(mask, dtype=bool)
        output[name] = {
            "mae": float(np.mean(np.abs(delta[selected]))),
            "mse": float(np.mean(delta[selected] ** 2)),
            "count": int(np.count_nonzero(selected)),
        }
    return output


def relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (float(control) - float(method)) / max(abs(float(control)), EPS))


def method_predictions(
    base: np.ndarray,
    hard_real: np.ndarray,
    specialist: np.ndarray,
    batch_gate: np.ndarray,
    streaming_gate: np.ndarray,
    ema_gate: np.ndarray,
    hysteresis: np.ndarray,
    alpha: float,
) -> Dict[str, np.ndarray]:
    all_rows = np.ones(base.shape[0], dtype=bool)
    return {
        "Base": np.asarray(base),
        "Specialist": np.asarray(specialist),
        "HardReal-Global-Soft": route_prediction(base, hard_real, all_rows, alpha),
        "HardReal-StreamingRisk-Soft": route_prediction(
            base, hard_real, streaming_gate, alpha
        ),
        "Global-Soft": route_prediction(base, specialist, all_rows, alpha),
        "BatchRisk-Soft": route_prediction(base, specialist, batch_gate, alpha),
        "StreamingRisk-HardSwitch": route_prediction(base, specialist, streaming_gate, 1.0),
        "StreamingRisk-Soft": route_prediction(base, specialist, streaming_gate, alpha),
        "CausalDayEMA-Soft": route_prediction(base, specialist, ema_gate, alpha),
        "TemporalHysteresis-Soft": route_prediction(base, specialist, hysteresis, alpha),
    }


def aggregate_seed_metrics(
    seed_metrics: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for method in METHODS:
        output[method] = {}
        for segment in ("development", "confirmation"):
            output[method][segment] = {}
            for subset in ("hard", "normal", "all", "active", "inactive"):
                output[method][segment][subset] = {}
                for metric in ("mae", "mse"):
                    values = np.asarray(
                        [
                            result[method][segment][subset][metric]
                            for result in seed_metrics.values()
                        ],
                        dtype=np.float64,
                    )
                    output[method][segment][subset][metric] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=1)),
                        "by_seed": {
                            seed: float(value)
                            for seed, value in zip(seed_metrics.keys(), values)
                        },
                    }
                output[method][segment][subset]["count"] = int(
                    next(iter(seed_metrics.values()))[method][segment][subset]["count"]
                )

    for method in METHODS:
        output[method]["improvement_vs_base_pct"] = {}
        for segment in ("development", "confirmation"):
            output[method]["improvement_vs_base_pct"][segment] = {
                subset: {
                    metric: relative_improvement(
                        output["Base"][segment][subset][metric]["mean"],
                        output[method][segment][subset][metric]["mean"],
                    )
                    for metric in ("mae", "mse")
                }
                for subset in ("hard", "normal", "all", "active", "inactive")
            }
        output[method]["confirmation_positive_seeds_vs_base"] = {
            subset: int(
                sum(
                    output[method]["confirmation"][subset]["mae"]["by_seed"][seed]
                    < output["Base"]["confirmation"][subset]["mae"]["by_seed"][seed]
                    for seed in seed_metrics
                )
            )
            for subset in ("hard", "normal", "all", "active")
        }
    return output


def plot_result(result: Mapping[str, Any], output_path: Path, title: str) -> None:
    shown = (
        "Base",
        "Specialist",
        "HardReal-StreamingRisk-Soft",
        "Global-Soft",
        "StreamingRisk-HardSwitch",
        "StreamingRisk-Soft",
        "TemporalHysteresis-Soft",
    )
    subsets = ("hard", "normal", "all")
    figure, axes = plt.subplots(1, 3, figsize=(18.0, 4.5), constrained_layout=True)
    colors = ("#777777", "#cc79a7", "#56b4e9", "#e69f00", "#d55e00", "#0072b2", "#009e73")
    labels = (
        "Base",
        "Specialist",
        "Hard-real\nrisk soft",
        "Global\nsoft",
        "Risk hard\nswitch",
        "Risk\nsoft",
        "Hysteresis\nsoft",
    )
    for axis, subset in zip(axes, subsets):
        values = [
            result[method]["improvement_vs_base_pct"]["confirmation"][subset]["mae"]
            for method in shown
        ]
        axis.bar(np.arange(len(shown)), values, color=colors)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(shown)), labels, rotation=8)
        axis.tick_params(axis="x", labelsize=8)
        axis.set_title(subset.capitalize())
        axis.set_ylabel("MAE improvement vs Base (%)")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(title + " — causal hard-specialist routing")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = yaml.safe_load(config_path.read_text())
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()[:12]
    hard_root = project_path(config["sources"]["hard_specialist_root"])
    inference_root = project_path(config["sources"]["inference_rag_root"])
    output_dir = project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    output_dir.mkdir(parents=True, exist_ok=True)
    alpha = float(config["routing"]["soft_alpha"])
    risk_quantile = float(config["routing"]["risk_quantile"])
    specialist_group = str(config["routing"]["specialist_group"])
    component_names = [str(value) for value in config["routing"]["risk_components"]]
    combination_results: Dict[str, Any] = {}

    for item in config["combinations"]:
        dataset_name = str(item["dataset"])
        model_name = str(item["model"])
        key = f"{dataset_name}::{model_name}"
        combo_source = hard_root / "combinations" / dataset_name / model_name
        source_summary = json.loads((combo_source / "summary.json").read_text())
        source_artifact = Path(source_summary["protocol"]["source_artifact"])
        with np.load(source_artifact, allow_pickle=False) as bundle:
            anchor_error = bundle["anchor_errors"]
            development_mask = bundle["development_mask"].astype(bool)
            confirmation_mask = bundle["confirmation_mask"].astype(bool)
            batch_gate = bundle["development_target"].astype(bool) | bundle[
                "confirmation_target"
            ].astype(bool)
            component_map = {name: bundle[name] for name in component_names}
            components = [component_map[name] for name in component_names]
        with np.load(
            inference_root / "combinations" / dataset_name / model_name / "retrieval_predictions.npz",
            allow_pickle=False,
        ) as bundle:
            target = bundle["target"]

        risk = development_calibrated_risk(components, development_mask)
        threshold = float(np.quantile(risk[development_mask], risk_quantile))
        streaming_gate = risk >= threshold
        ema_risk = causal_ema(risk, int(item["daily_cycle_windows"]))
        ema_threshold = float(np.quantile(ema_risk[development_mask], risk_quantile))
        ema_gate = ema_risk >= ema_threshold
        on_threshold = float(
            np.quantile(risk[development_mask], float(config["routing"]["hysteresis_on_quantile"]))
        )
        off_threshold = float(
            np.quantile(risk[development_mask], float(config["routing"]["hysteresis_off_quantile"]))
        )
        temporal_hysteresis = hysteresis_gate(risk, on_threshold, off_threshold)
        hard_percent = float(config["evaluation"]["hard_percent"])
        hard_masks = {
            "development": top_percent_mask(anchor_error, development_mask, hard_percent),
            "confirmation": top_percent_mask(anchor_error, confirmation_mask, hard_percent),
        }
        segment_masks = {"development": development_mask, "confirmation": confirmation_mask}
        seed_metrics: Dict[str, Any] = {}
        saved_predictions: Dict[str, Dict[str, np.ndarray]] = {}
        prediction_dir = output_dir / "combinations" / dataset_name / model_name / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        for seed in ("2024", "2025", "2026"):
            with np.load(combo_source / "runs" / "Full-real" / seed / "predictions.npz") as bundle:
                base = bundle["validation"]
            with np.load(
                combo_source / "runs" / "Hard-real-only" / seed / "predictions.npz"
            ) as bundle:
                hard_real = bundle["validation"]
            with np.load(combo_source / "runs" / specialist_group / seed / "predictions.npz") as bundle:
                specialist = bundle["validation"]
            predictions = method_predictions(
                base,
                hard_real,
                specialist,
                batch_gate,
                streaming_gate,
                ema_gate,
                temporal_hysteresis,
                alpha,
            )
            saved_predictions[seed] = predictions
            seed_metrics[seed] = {}
            for method, prediction in predictions.items():
                seed_metrics[seed][method] = {}
                for segment, segment_mask in segment_masks.items():
                    active = segment_mask & streaming_gate
                    masks = {
                        "hard": hard_masks[segment],
                        "normal": segment_mask & ~hard_masks[segment],
                        "all": segment_mask,
                        "active": active,
                        "inactive": segment_mask & ~streaming_gate,
                    }
                    seed_metrics[seed][method][segment] = forecast_metrics(
                        prediction, target, masks
                    )
            np.savez_compressed(
                prediction_dir / f"{seed}.npz",
                base=predictions["Base"],
                specialist=predictions["Specialist"],
                hard_real_streaming_risk_soft=predictions[
                    "HardReal-StreamingRisk-Soft"
                ],
                streaming_risk_soft=predictions["StreamingRisk-Soft"],
            )

        aggregate = aggregate_seed_metrics(seed_metrics)
        risk_ablation: Dict[str, Any] = {}
        ablation_components = {
            "full": component_names,
            "latent_dispersion": ["latent_distance", "time_dispersion"],
            "latent_only": ["latent_distance"],
            "dispersion_only": ["time_dispersion"],
            "uncertainty_only": ["uncertainty"],
        }
        for variant, names in ablation_components.items():
            variant_risk = development_calibrated_risk(
                [component_map[name] for name in names], development_mask
            )
            variant_threshold = float(
                np.quantile(variant_risk[development_mask], risk_quantile)
            )
            variant_gate = variant_risk >= variant_threshold
            risk_ablation[variant] = {"segments": {}}
            for segment, segment_mask in segment_masks.items():
                masks = {
                    "hard": hard_masks[segment],
                    "normal": segment_mask & ~hard_masks[segment],
                    "all": segment_mask,
                    "active": segment_mask & variant_gate,
                }
                values = {subset: [] for subset in masks}
                for seed, predictions in saved_predictions.items():
                    routed = route_prediction(
                        predictions["Base"],
                        predictions["Specialist"],
                        variant_gate,
                        alpha,
                    )
                    for subset, mask in masks.items():
                        base_mae = float(
                            np.mean(np.abs(predictions["Base"][mask] - target[mask]))
                        )
                        method_mae = float(np.mean(np.abs(routed[mask] - target[mask])))
                        values[subset].append(relative_improvement(base_mae, method_mae))
                risk_ablation[variant]["segments"][segment] = {
                    "active_fraction": float(np.mean(variant_gate[segment_mask])),
                    "mae_improvement_vs_base_pct": {
                        subset: {
                            "mean": float(np.mean(subset_values)),
                            "by_seed": {
                                seed: float(value)
                                for seed, value in zip(saved_predictions.keys(), subset_values)
                            },
                        }
                        for subset, subset_values in values.items()
                    },
                }
        temporal_thirds: Dict[str, Any] = {}
        confirmation_rows = np.flatnonzero(confirmation_mask)
        for block_index, block_rows in enumerate(np.array_split(confirmation_rows, 3), 1):
            block = np.zeros(confirmation_mask.shape[0], dtype=bool)
            block[block_rows] = True
            block_masks = {
                "hard": block & hard_masks["confirmation"],
                "normal": block & ~hard_masks["confirmation"],
                "all": block,
                "active": block & streaming_gate,
            }
            temporal_thirds[str(block_index)] = {
                "active_fraction": float(np.mean(streaming_gate[block])),
                "improvement_vs_base_pct": {},
            }
            for subset, block_mask in block_masks.items():
                improvements = []
                for seed, predictions in saved_predictions.items():
                    base_delta = predictions["Base"][block_mask] - target[block_mask]
                    method_delta = (
                        predictions["StreamingRisk-Soft"][block_mask] - target[block_mask]
                    )
                    base_mae = float(np.mean(np.abs(base_delta)))
                    method_mae = float(np.mean(np.abs(method_delta)))
                    improvements.append(relative_improvement(base_mae, method_mae))
                temporal_thirds[str(block_index)]["improvement_vs_base_pct"][subset] = {
                    "mae_mean": float(np.mean(improvements)),
                    "mae_by_seed": {
                        seed: float(value)
                        for seed, value in zip(saved_predictions.keys(), improvements)
                    },
                }
        tolerance = float(config["evaluation"]["no_material_harm_tolerance_pct"])
        candidate = aggregate["StreamingRisk-Soft"]["improvement_vs_base_pct"]["confirmation"]
        checks = {
            "hard_mae_no_material_harm": candidate["hard"]["mae"] >= -tolerance,
            "hard_mse_no_material_harm": candidate["hard"]["mse"] >= -tolerance,
            "normal_mae_no_material_harm": candidate["normal"]["mae"] >= -tolerance,
            "normal_mse_no_material_harm": candidate["normal"]["mse"] >= -tolerance,
            "overall_mae_positive": candidate["all"]["mae"] > 0.0,
            "overall_mse_positive": candidate["all"]["mse"] > 0.0,
        }
        result = {
            "protocol": {
                "dataset": dataset_name,
                "model": model_name,
                "specialist_group": specialist_group,
                "soft_alpha": alpha,
                "risk": "geometric mean of development-ECDF calibrated latent distance, Time-donor dispersion, and MC-dropout uncertainty",
                "risk_threshold": threshold,
                "development_active_fraction": float(np.mean(streaming_gate[development_mask])),
                "confirmation_active_fraction": float(np.mean(streaming_gate[confirmation_mask])),
                "current_or_future_query_batch_used_for_confirmation_calibration": False,
                "confirmation_labels_used_for_routing": False,
                "test_accessed": False,
            },
            "aggregate": aggregate,
            "risk_ablation": risk_ablation,
            "temporal_thirds": temporal_thirds,
            "candidate_gate": {
                "tolerance_pct": tolerance,
                "checks": checks,
                "passed": bool(all(checks.values())),
            },
        }
        combination_results[key] = result
        combo_output = output_dir / "combinations" / dataset_name / model_name
        np.savez_compressed(
            combo_output / "routing_masks.npz",
            risk=risk,
            streaming_gate=streaming_gate,
            ema_risk=ema_risk,
            ema_gate=ema_gate,
            temporal_hysteresis=temporal_hysteresis,
            development_mask=development_mask,
            confirmation_mask=confirmation_mask,
            development_hard=hard_masks["development"],
            confirmation_hard=hard_masks["confirmation"],
        )
        write_json(combo_output / "summary.json", result)
        plot_result(
            aggregate,
            combo_output / "figures" / "routing_results.png",
            key,
        )

    project_passed = bool(
        all(value["candidate_gate"]["passed"] for value in combination_results.values())
    )
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "candidate": "StreamingRisk-Soft",
            "specialist": specialist_group,
            "soft_alpha": alpha,
            "validation_labels_used_for_routing": False,
            "confirmation_query_batch_used_for_risk_ranking": False,
            "test_accessed": False,
        },
        "combinations": combination_results,
        "project_gate_passed": project_passed,
    }
    write_json(output_dir / "summary.json", summary)
    print(output_dir / "summary.json")


if __name__ == "__main__":
    main()
