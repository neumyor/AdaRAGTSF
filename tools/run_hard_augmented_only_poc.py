#!/usr/bin/env python3
"""Train standalone forecasters on hard-region real/synthetic samples only.

The experiment reuses frozen CDRAG artifacts.  It never constructs the test
split.  Checkpoint selection uses only the earlier validation development
block and its frozen label-free risk mask; all reported primary metrics are on
the embargoed confirmation block.
"""
from __future__ import annotations

import argparse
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
)
from tools.run_model_conditioned_transition_rag import top_percent_mask
from tools.tail_synthesis_utils import collect_windows


GROUPS = ("Full-real", "Hard-real-only", "Synth-only", "Hard+Synth-only")
EPS = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hard-augmented-only training POC")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_yaml(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return payload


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


def relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (float(control) - float(method)) / max(abs(float(control)), EPS))


def evaluation_masks(
    anchor_errors: np.ndarray,
    segment: np.ndarray,
    detected_hard: np.ndarray,
    hard_percent: float,
) -> Dict[str, np.ndarray]:
    segment = np.asarray(segment, dtype=bool)
    detected_hard = np.asarray(detected_hard, dtype=bool) & segment
    oracle_hard = top_percent_mask(np.asarray(anchor_errors), segment, float(hard_percent))
    return {
        "all": segment,
        "hard": oracle_hard,
        "normal": segment & ~oracle_hard,
        "detected_hard": detected_hard,
        "detected_normal": segment & ~detected_hard,
    }


def forecast_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, float | int]]:
    absolute = np.abs(np.asarray(prediction) - np.asarray(target))
    squared = (np.asarray(prediction) - np.asarray(target)) ** 2
    output: Dict[str, Dict[str, float | int]] = {}
    for name, mask in masks.items():
        selected = np.asarray(mask, dtype=bool)
        if not np.any(selected):
            raise ValueError(f"Empty evaluation mask: {name}")
        output[name] = {
            "mae": float(np.mean(absolute[selected])),
            "mse": float(np.mean(squared[selected])),
            "count": int(np.count_nonzero(selected)),
        }
    return output


def choose_checkpoint(curves: Mapping[str, Mapping[str, Any]]) -> int:
    """Choose the smallest update with minimum development detected-hard MAE."""

    candidates = sorted(
        (float(values["development"]["detected_hard"]["mae"]), int(update))
        for update, values in curves.items()
    )
    return int(candidates[0][1])


def clone_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_group(
    group: str,
    seed: int,
    dataset_name: str,
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    development_masks: Mapping[str, np.ndarray],
    confirmation_masks: Mapping[str, np.ndarray],
    source_config: Mapping[str, Any],
    experiment_config: Mapping[str, Any],
    run_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    result_path = run_dir / "results.json"
    prediction_path = run_dir / "predictions.npz"
    checkpoint_path = run_dir / "checkpoint.pth"
    if result_path.exists() and prediction_path.exists() and checkpoint_path.exists() and not force:
        return json.loads(result_path.read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    threads = int(experiment_config["training"]["torch_num_threads"])
    torch.set_num_threads(threads)
    _set_seed(int(seed))
    model = build_model(model_name, train_x.shape[2], source_config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(experiment_config["training"]["learning_rate"])
    )
    rng = np.random.default_rng(int(seed) + 101)
    order = rng.permutation(train_x.shape[0])
    cursor = 0
    batch_size = int(experiment_config["training"]["batch_size"])
    eval_batch = int(experiment_config["training"]["eval_batch_size"])
    pool_bins = int(source_config["atlas"]["representation_pool_bins"])
    checkpoints = sorted({int(value) for value in experiment_config["training"]["checkpoints"]})
    max_updates = checkpoints[-1]
    curves: Dict[str, Dict[str, Any]] = {}
    states: Dict[int, Dict[str, torch.Tensor]] = {}
    losses: list[float] = []
    started = perf_counter()

    for update in range(1, max_updates + 1):
        model.train()
        rows, order, cursor = _cycle_rows(order, cursor, batch_size, rng)
        batch_x = torch.from_numpy(train_x[rows]).float()
        batch_y = torch.from_numpy(train_y[rows]).float()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch_x, None, None, None)
        loss = torch.mean((prediction - batch_y) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if update in checkpoints:
            validation_prediction, _ = predict_and_represent(
                model_name, model, validation_x, eval_batch, pool_bins
            )
            curves[str(update)] = {
                "development": forecast_metrics(
                    validation_prediction, validation_y, development_masks
                ),
                "confirmation_audit": forecast_metrics(
                    validation_prediction, validation_y, confirmation_masks
                ),
                "train_mse_last_25": float(np.mean(losses[-25:])),
            }
            states[update] = clone_state(model)

    selected_update = choose_checkpoint(curves)
    model.load_state_dict(states[selected_update])
    selected_prediction, _ = predict_and_represent(
        model_name, model, validation_x, eval_batch, pool_bins
    )
    selected_metrics = {
        "development": forecast_metrics(selected_prediction, validation_y, development_masks),
        "confirmation": forecast_metrics(selected_prediction, validation_y, confirmation_masks),
    }
    torch.save(model.state_dict(), checkpoint_path)
    np.savez_compressed(
        prediction_path,
        validation=selected_prediction,
        selected_update=np.asarray(selected_update, dtype=np.int64),
    )
    result = {
        "group": group,
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(seed),
        "training_samples": int(train_x.shape[0]),
        "selected_update": int(selected_update),
        "selection_rule": "minimum development detected_hard MAE; ties use fewer updates",
        "metrics": selected_metrics,
        "curves": curves,
        "training": {
            "max_updates": int(max_updates),
            "batch_size": int(batch_size),
            "sample_draws_to_selected": int(selected_update * batch_size),
            "effective_passes_to_selected": float(
                selected_update * batch_size / train_x.shape[0]
            ),
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "wall_seconds": float(perf_counter() - started),
        },
        "validation_labels_used_for_training": False,
        "confirmation_used_for_checkpoint_selection": False,
        "test_accessed": False,
    }
    write_json(result_path, result)
    return result


def aggregate_runs(runs: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    max_update = max(
        int(update)
        for group_runs in runs.values()
        for result in group_runs.values()
        for update in result["curves"]
    )
    for group, seed_runs in runs.items():
        output[group] = {
            "training_samples": int(next(iter(seed_runs.values()))["training_samples"]),
            "selected_updates": {
                seed: int(result["selected_update"]) for seed, result in seed_runs.items()
            },
            "effective_passes": {
                seed: float(result["training"]["effective_passes_to_selected"])
                for seed, result in seed_runs.items()
            },
            "confirmation": {},
            "fixed_max_update_confirmation": {},
        }
        for subset in ("hard", "normal", "all", "detected_hard", "detected_normal"):
            output[group]["confirmation"][subset] = {}
            output[group]["fixed_max_update_confirmation"][subset] = {}
            for metric in ("mae", "mse"):
                values = np.asarray(
                    [
                        result["metrics"]["confirmation"][subset][metric]
                        for result in seed_runs.values()
                    ],
                    dtype=np.float64,
                )
                output[group]["confirmation"][subset][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "by_seed": {
                        seed: float(value) for seed, value in zip(seed_runs, values)
                    },
                }
                fixed_values = np.asarray(
                    [
                        result["curves"][str(max_update)]["confirmation_audit"][subset][metric]
                        for result in seed_runs.values()
                    ],
                    dtype=np.float64,
                )
                output[group]["fixed_max_update_confirmation"][subset][metric] = {
                    "mean": float(np.mean(fixed_values)),
                    "std": float(np.std(fixed_values, ddof=1)),
                    "by_seed": {
                        seed: float(value) for seed, value in zip(seed_runs, fixed_values)
                    },
                }
            output[group]["confirmation"][subset]["count"] = int(
                next(iter(seed_runs.values()))["metrics"]["confirmation"][subset]["count"]
            )
            output[group]["fixed_max_update_confirmation"][subset]["count"] = int(
                next(iter(seed_runs.values()))["metrics"]["confirmation"][subset]["count"]
            )

    base = output["Full-real"]
    for group in output:
        output[group]["improvement_vs_full_real_pct"] = {
            subset: {
                metric: relative_improvement(
                    base["confirmation"][subset][metric]["mean"],
                    output[group]["confirmation"][subset][metric]["mean"],
                )
                for metric in ("mae", "mse")
            }
            for subset in ("hard", "normal", "all", "detected_hard", "detected_normal")
        }
        output[group]["fixed_max_update_improvement_vs_full_real_pct"] = {
            subset: {
                metric: relative_improvement(
                    base["fixed_max_update_confirmation"][subset][metric]["mean"],
                    output[group]["fixed_max_update_confirmation"][subset][metric]["mean"],
                )
                for metric in ("mae", "mse")
            }
            for subset in ("hard", "normal", "all", "detected_hard", "detected_normal")
        }
    output["_audit"] = {
        "fixed_max_update": int(max_update),
        "purpose": "separate checkpoint-selection effects from data-pool effects",
    }
    return output


def plot_combination(aggregate: Mapping[str, Any], output_path: Path, title: str) -> None:
    subsets = ("hard", "normal", "all")
    labels = {"hard": "Hard top-20%", "normal": "Normal 80%", "all": "All"}
    colors = {
        "Full-real": "#777777",
        "Hard-real-only": "#cc79a7",
        "Synth-only": "#0072b2",
        "Hard+Synth-only": "#009e73",
    }
    figure, axes = plt.subplots(1, 3, figsize=(14.7, 4.4), constrained_layout=True)
    x = np.arange(len(GROUPS))
    for axis, subset in zip(axes, subsets):
        means = [aggregate[group]["confirmation"][subset]["mae"]["mean"] for group in GROUPS]
        stds = [aggregate[group]["confirmation"][subset]["mae"]["std"] for group in GROUPS]
        axis.bar(x, means, yerr=stds, capsize=3, color=[colors[group] for group in GROUPS])
        axis.set_xticks(x, [group.replace("-only", "\nonly") for group in GROUPS], rotation=12)
        axis.set_title(labels[subset])
        axis.set_ylabel("Standardized MAE (lower is better)")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(title + " — standalone hard-pool training")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def load_combination_context(item: Mapping[str, Any], hard_percent: float) -> Dict[str, Any]:
    source_config_path = project_path(item["source_config"])
    source_config = load_yaml(source_config_path)
    dataset_name = str(item["dataset"])
    model_name = str(item["model"])
    args = _data_args(source_config["datasets"][dataset_name], source_config)
    train_data, _ = data_provider(args, flag="train")
    validation_data, _ = data_provider(args, flag="val")
    train_x, train_y, _ = collect_windows(train_data)
    validation_x, validation_y, _ = collect_windows(validation_data)
    artifact_path = project_path(item["source_artifact"])
    with np.load(artifact_path, allow_pickle=False) as bundle:
        artifact = {name: np.asarray(bundle[name]) for name in bundle.files}

    seed_rows = artifact["seed_rows"].astype(np.int64)
    hard_real_x = train_x[seed_rows]
    hard_real_y = train_y[seed_rows]
    synth_x = artifact["consensus_histories"].astype(np.float32)
    synth_y = artifact["consensus_futures"].astype(np.float32)
    if hard_real_x.shape != synth_x.shape or hard_real_y.shape != synth_y.shape:
        raise RuntimeError(f"Hard real and synthetic pools do not align: {dataset_name}::{model_name}")

    development_masks = evaluation_masks(
        artifact["anchor_errors"],
        artifact["development_mask"],
        artifact["development_target"],
        hard_percent,
    )
    confirmation_masks = evaluation_masks(
        artifact["anchor_errors"],
        artifact["confirmation_mask"],
        artifact["confirmation_target"],
        hard_percent,
    )
    pools = {
        "Full-real": (train_x, train_y),
        "Hard-real-only": (hard_real_x, hard_real_y),
        "Synth-only": (synth_x, synth_y),
        "Hard+Synth-only": (
            np.concatenate([hard_real_x, synth_x], axis=0),
            np.concatenate([hard_real_y, synth_y], axis=0),
        ),
    }
    return {
        "source_config": source_config,
        "source_config_path": source_config_path,
        "artifact_path": artifact_path,
        "train_x": train_x,
        "validation_x": validation_x,
        "validation_y": validation_y,
        "pools": pools,
        "development_masks": development_masks,
        "confirmation_masks": confirmation_masks,
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = load_yaml(config_path)
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()[:12]
    output_dir = project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_groups = tuple(str(value) for value in config["groups"])
    if requested_groups != GROUPS:
        raise ValueError(f"Groups must be exactly {GROUPS}")

    combination_results: Dict[str, Any] = {}
    for item in config["combinations"]:
        dataset_name = str(item["dataset"])
        model_name = str(item["model"])
        key = f"{dataset_name}::{model_name}"
        print(f"Preparing {key}", flush=True)
        context = load_combination_context(item, float(config["evaluation"]["hard_percent"]))
        combo_dir = output_dir / "combinations" / dataset_name / model_name
        runs: Dict[str, Dict[str, Any]] = {group: {} for group in GROUPS}
        for group in GROUPS:
            pool_x, pool_y = context["pools"][group]
            for seed in [int(value) for value in config["experiment"]["seeds"]]:
                print(f"Training {key} {group} seed={seed}", flush=True)
                runs[group][str(seed)] = train_group(
                    group,
                    seed,
                    dataset_name,
                    model_name,
                    pool_x,
                    pool_y,
                    context["validation_x"],
                    context["validation_y"],
                    context["development_masks"],
                    context["confirmation_masks"],
                    context["source_config"],
                    config,
                    combo_dir / "runs" / group / str(seed),
                    args.force,
                )
        aggregate = aggregate_runs(runs)
        combination_results[key] = {
            "protocol": {
                "source_config": str(context["source_config_path"]),
                "source_artifact": str(context["artifact_path"]),
                "full_train_samples": int(context["train_x"].shape[0]),
                "hard_seed_samples": int(context["pools"]["Hard-real-only"][0].shape[0]),
                "synthetic_samples": int(context["pools"]["Synth-only"][0].shape[0]),
                "development_count": int(np.count_nonzero(context["development_masks"]["all"])),
                "confirmation_count": int(np.count_nonzero(context["confirmation_masks"]["all"])),
                "confirmation_hard_count": int(np.count_nonzero(context["confirmation_masks"]["hard"])),
                "confirmation_detected_hard_count": int(
                    np.count_nonzero(context["confirmation_masks"]["detected_hard"])
                ),
                "hard_definition": "top-20% anchor Base sample error within confirmation; evaluation only",
                "detected_hard_definition": "frozen label-free risk top-20%; used for development checkpoint selection",
                "test_accessed": False,
            },
            "aggregate": aggregate,
        }
        write_json(combo_dir / "summary.json", combination_results[key])
        plot_combination(
            aggregate,
            combo_dir / "figures" / "hard_augmented_only_results.png",
            key,
        )

    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "groups": list(GROUPS),
            "seeds": [int(value) for value in config["experiment"]["seeds"]],
            "checkpoint_candidates": [int(value) for value in config["training"]["checkpoints"]],
            "checkpoint_selection": "development frozen-risk top-20% MAE",
            "primary_evaluation": "confirmation anchor-error hard top-20%, normal 80%, and all",
            "validation_labels_used_for_training": False,
            "confirmation_used_for_checkpoint_selection": False,
            "test_accessed": False,
        },
        "combinations": combination_results,
    }
    write_json(output_dir / "summary.json", summary)
    print(f"Wrote {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
