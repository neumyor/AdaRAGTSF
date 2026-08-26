"""Validation-only screen for better tail detection and RAG synthesis.

The script never constructs or reads the test split. It selects candidates on
the first validation time block and confirms the selected detector/mechanism on
a later block separated by a full input+forecast window gap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
import yaml
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from models import TSMixer
from tools.tail_synthesis_utils import (
    build_tail_detector_features,
    collect_windows,
    sample_errors,
    synthesize_aligned_neighbor_mix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Screen improved tail synthesis without test access")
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
    path.write_text(json.dumps(_json_ready(dict(payload)), indent=2, ensure_ascii=False) + "\n")


def _load_config(path: Path) -> tuple[Dict[str, Any], str]:
    resolved = path.expanduser().resolve()
    raw = resolved.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {resolved}")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def _resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _data_args(config: Mapping[str, Any]) -> SimpleNamespace:
    values = {**config["data"], **config["window"]}
    values.setdefault("batch_size", int(config["training"]["batch_size"]))
    values.setdefault("num_workers", 0)
    return SimpleNamespace(**values)


def _model_args(config: Mapping[str, Any], channels: int) -> SimpleNamespace:
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=int(config["window"]["seq_len"]),
        pred_len=int(config["window"]["pred_len"]),
        enc_in=int(channels),
        d_model=int(config["model"]["d_model"]),
        dropout=float(config["model"]["dropout"]),
        e_layers=int(config["model"]["e_layers"]),
    )


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _predict(model: torch.nn.Module, histories: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, histories.shape[0], int(batch_size)):
            batch = torch.from_numpy(histories[start : start + int(batch_size)]).float()
            outputs.append(model(batch, None, None, None).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def _cycle_rows(
    order: np.ndarray,
    cursor: int,
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    pieces = []
    remaining = int(size)
    while remaining > 0:
        available = order.size - cursor
        take = min(remaining, available)
        pieces.append(order[cursor : cursor + take])
        cursor += take
        remaining -= take
        if cursor == order.size:
            order = rng.permutation(order.size)
            cursor = 0
    return np.concatenate(pieces), order, cursor


def _train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    auxiliary_x: np.ndarray | None = None,
    auxiliary_y: np.ndarray | None = None,
    auxiliary_weight: float | None = None,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    if (auxiliary_x is None) != (auxiliary_y is None):
        raise ValueError("Auxiliary histories and futures must be supplied together")
    _set_seed(seed)
    train_cfg = config["training"]
    synth_cfg = config["synthesis"]
    model = TSMixer.Model(_model_args(config, train_x.shape[2])).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    real_rng = np.random.default_rng(int(seed) + 101)
    real_order = real_rng.permutation(train_x.shape[0])
    real_cursor = 0
    auxiliary_rng = np.random.default_rng(int(seed) + 211)
    if auxiliary_x is not None:
        auxiliary_order = auxiliary_rng.permutation(auxiliary_x.shape[0])
        auxiliary_cursor = 0
    else:
        auxiliary_order = np.empty(0, dtype=np.int64)
        auxiliary_cursor = 0

    updates = int(train_cfg["fixed_updates"])
    batch_size = int(train_cfg["batch_size"])
    auxiliary_batch_size = int(synth_cfg["auxiliary_batch_size"])
    effective_auxiliary_weight = (
        float(synth_cfg["auxiliary_loss_weight"])
        if auxiliary_weight is None
        else float(auxiliary_weight)
    )
    real_losses = []
    auxiliary_losses = []
    started = perf_counter()
    model.train()
    for _ in range(updates):
        real_rows, real_order, real_cursor = _cycle_rows(real_order, real_cursor, batch_size, real_rng)
        batch_x = torch.from_numpy(train_x[real_rows]).float()
        batch_y = torch.from_numpy(train_y[real_rows]).float()
        optimizer.zero_grad(set_to_none=True)
        real_loss = torch.mean((model(batch_x, None, None, None) - batch_y) ** 2)
        loss = real_loss
        real_losses.append(float(real_loss.detach().cpu()))
        if auxiliary_x is not None:
            auxiliary_rows, auxiliary_order, auxiliary_cursor = _cycle_rows(
                auxiliary_order,
                auxiliary_cursor,
                auxiliary_batch_size,
                auxiliary_rng,
            )
            aux_x = torch.from_numpy(auxiliary_x[auxiliary_rows]).float()
            aux_y = torch.from_numpy(auxiliary_y[auxiliary_rows]).float()
            auxiliary_loss = torch.mean((model(aux_x, None, None, None) - aux_y) ** 2)
            auxiliary_losses.append(float(auxiliary_loss.detach().cpu()))
            loss = real_loss + effective_auxiliary_weight * auxiliary_loss
        loss.backward()
        optimizer.step()
    return model, {
        "updates": updates,
        "real_batch_size": batch_size,
        "real_sample_draws": int(updates * batch_size),
        "real_sampling": "shuffled_cycles_without_replacement",
        "auxiliary_batch_size": auxiliary_batch_size if auxiliary_x is not None else 0,
        "auxiliary_sample_draws": int(updates * auxiliary_batch_size) if auxiliary_x is not None else 0,
        "auxiliary_loss_weight": effective_auxiliary_weight if auxiliary_x is not None else 0.0,
        "final_100_real_mse": float(np.mean(real_losses[-100:])),
        "final_100_auxiliary_mse": float(np.mean(auxiliary_losses[-100:])) if auxiliary_losses else None,
        "wall_seconds": float(perf_counter() - started),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def _temporal_masks(count: int, development_fraction: float, gap: int) -> Dict[str, np.ndarray]:
    split = int(round(count * float(development_fraction)))
    left_gap = int(gap) // 2
    right_gap = int(gap) - left_gap
    development_end = split - left_gap
    confirmation_start = split + right_gap
    if development_end < 100 or count - confirmation_start < 100:
        raise ValueError("Development/confirmation split is too small after the temporal gap")
    development = np.zeros(count, dtype=bool)
    confirmation = np.zeros(count, dtype=bool)
    development[:development_end] = True
    confirmation[confirmation_start:] = True
    return {"development": development, "confirmation": confirmation}


def _rank_fraction(values: np.ndarray) -> np.ndarray:
    return (rankdata(np.asarray(values, dtype=np.float64), method="average") / len(values)).astype(np.float32)


def _top_mask(score: np.ndarray, base_mask: np.ndarray, percent: float) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(base_mask, dtype=bool) & np.isfinite(score))
    output = np.zeros(score.size, dtype=bool)
    if rows.size == 0:
        return output
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    output[rows[np.argsort(score[rows])[-count:]]] = True
    return output


def _finite_spearman(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(valid) < 3:
        return float("nan")
    value = spearmanr(left[valid], right[valid]).correlation
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def _detector_metrics(
    score: np.ndarray,
    target_error: np.ndarray,
    segment_mask: np.ndarray,
    percent: float,
) -> Dict[str, Any]:
    predicted = _top_mask(score, segment_mask, percent)
    oracle = _top_mask(target_error, segment_mask, percent)
    selected = target_error[predicted]
    overall = target_error[segment_mask]
    overlap = np.count_nonzero(predicted & oracle)
    oracle_count = max(1, np.count_nonzero(oracle))
    return {
        "samples": int(np.count_nonzero(segment_mask)),
        "tail_samples": int(np.count_nonzero(predicted)),
        "spearman": _finite_spearman(score, target_error, segment_mask),
        "top20_recall": float(overlap / oracle_count),
        "selected_tail_mae": float(np.mean(selected)),
        "overall_mae": float(np.mean(overall)),
        "hardness_lift_pct": float(100.0 * (np.mean(selected) - np.mean(overall)) / np.mean(overall)),
    }


def _aligned_neighbor_statistics(
    query_x: np.ndarray,
    corpus_x: np.ndarray,
    corpus_y: np.ndarray,
    neighbor_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean_future = np.empty((query_x.shape[0], corpus_y.shape[1], corpus_y.shape[2]), dtype=np.float32)
    spread = np.empty(query_x.shape[0], dtype=np.float32)
    for row in range(query_x.shape[0]):
        neighbors = neighbor_rows[row]
        neighbors = neighbors[(neighbors >= 0) & (neighbors < corpus_x.shape[0])]
        if neighbors.size == 0:
            raise RuntimeError(f"Validation row {row} has no retrieved neighbor")
        query_mean = query_x[row].mean(axis=0, keepdims=True)
        query_std = np.clip(query_x[row].std(axis=0, keepdims=True), 1.0e-6, None)
        neighbor_x = corpus_x[neighbors]
        neighbor_y = corpus_y[neighbors]
        neighbor_mean = neighbor_x.mean(axis=1, keepdims=True)
        neighbor_std = np.clip(neighbor_x.std(axis=1, keepdims=True), 1.0e-6, None)
        aligned = (neighbor_y - neighbor_mean) / neighbor_std * query_std[None, :, :] + query_mean[None, :, :]
        mean_future[row] = aligned.mean(axis=0)
        spread[row] = float(np.mean(np.std(aligned, axis=0)))
    return mean_future, spread


def _screen_detectors(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    profile: Mapping[str, np.ndarray],
    base_experiment: Path,
    config: Mapping[str, Any],
    output_dir: Path,
) -> tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    seeds = [int(seed) for seed in config["experiment"]["seeds"]]
    predictions = []
    sample_mae = []
    for seed in seeds:
        path = base_experiment / "runs" / "B1" / str(seed) / "predictions.npz"
        with np.load(path, allow_pickle=False) as bundle:
            predictions.append(np.asarray(bundle["val_pred"], dtype=np.float32))
            sample_mae.append(np.asarray(bundle["val_sample_mae"], dtype=np.float32))
    predictions_array = np.stack(predictions, axis=0)
    target_error = np.mean(np.stack(sample_mae, axis=0), axis=0)
    ensemble_prediction = predictions_array.mean(axis=0)
    ensemble_disagreement = predictions_array.std(axis=0).mean(axis=(1, 2))
    train_predictions = []
    for seed in seeds:
        model = TSMixer.Model(_model_args(config, train_x.shape[2])).float()
        checkpoint = base_experiment / "runs" / "B1" / str(seed) / "checkpoint.pth"
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - compatibility with older torch
            state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state)
        train_predictions.append(_predict(model, train_x, int(config["training"]["eval_batch_size"])))
    train_ensemble_disagreement = np.stack(train_predictions, axis=0).std(axis=0).mean(axis=(1, 2))
    neighbor_prediction, neighbor_spread = _aligned_neighbor_statistics(
        val_x,
        train_x,
        train_y,
        np.asarray(profile["val_neighbors"], dtype=np.int64),
    )
    retrieval_disagreement = np.mean(np.abs(neighbor_prediction - ensemble_prediction), axis=(1, 2))

    detector_cfg = config["detector"]
    train_features, feature_names = build_tail_detector_features(
        train_x,
        pred_len=int(config["window"]["pred_len"]),
        seasonal_lag=int(detector_cfg["seasonal_lag"]),
    )
    val_features, _ = build_tail_detector_features(
        val_x,
        pred_len=int(config["window"]["pred_len"]),
        seasonal_lag=int(detector_cfg["seasonal_lag"]),
    )
    oof_error = np.asarray(profile["train_oof_errors"], dtype=np.float32)
    oof_mask = np.isfinite(oof_error)
    target = np.log1p(oof_error[oof_mask])
    models = {
        "compact_ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "compact_extra_trees": ExtraTreesRegressor(
            n_estimators=int(detector_cfg["random_forest_trees"]),
            min_samples_leaf=int(detector_cfg["random_forest_min_samples_leaf"]),
            max_features=float(detector_cfg["random_forest_max_features"]),
            random_state=7301,
            n_jobs=4,
        ),
        "compact_hist_gradient": HistGradientBoostingRegressor(
            max_iter=int(detector_cfg["histogram_iterations"]),
            max_leaf_nodes=int(detector_cfg["histogram_leaf_nodes"]),
            min_samples_leaf=int(detector_cfg["histogram_min_samples_leaf"]),
            l2_regularization=float(detector_cfg["histogram_l2"]),
            learning_rate=0.05,
            random_state=7302,
        ),
    }
    scores: Dict[str, np.ndarray] = {
        "legacy_density": np.asarray(profile["val_density"], dtype=np.float32),
        "legacy_ridge_hardness": np.asarray(profile["val_hardness"], dtype=np.float32),
        "ensemble_disagreement": ensemble_disagreement.astype(np.float32),
        "retrieval_disagreement": retrieval_disagreement.astype(np.float32),
        "neighbor_future_spread": neighbor_spread.astype(np.float32),
    }
    train_learned_scores: Dict[str, np.ndarray] = {}
    for name, model in models.items():
        started = perf_counter()
        model.fit(train_features[oof_mask], target)
        scores[name] = np.asarray(model.predict(val_features), dtype=np.float32)
        train_learned_scores[name] = np.asarray(model.predict(train_features), dtype=np.float32)
        print(f"Detector {name}: fit+predict {perf_counter() - started:.2f}s", flush=True)

    uncertainty = np.mean(
        np.stack(
            [
                _rank_fraction(scores["ensemble_disagreement"]),
                _rank_fraction(scores["retrieval_disagreement"]),
                _rank_fraction(scores["neighbor_future_spread"]),
            ],
            axis=0,
        ),
        axis=0,
    )
    scores["uncertainty_composite"] = uncertainty.astype(np.float32)
    for learned in ("compact_ridge", "compact_extra_trees", "compact_hist_gradient"):
        scores[f"{learned}_plus_uncertainty"] = np.mean(
            np.stack([_rank_fraction(scores[learned]), _rank_fraction(uncertainty)], axis=0),
            axis=0,
        ).astype(np.float32)
    blend_weights = tuple(float(value) for value in detector_cfg.get("hist_gradient_ensemble_weights", []))
    for ensemble_weight in blend_weights:
        name = f"hist_gradient_ensemble_blend_e{int(ensemble_weight * 100):02d}"
        scores[name] = (
            ensemble_weight * _rank_fraction(scores["ensemble_disagreement"])
            + (1.0 - ensemble_weight) * _rank_fraction(scores["compact_hist_gradient"])
        ).astype(np.float32)

    masks = _temporal_masks(
        val_x.shape[0],
        float(detector_cfg["validation_development_fraction"]),
        int(detector_cfg["temporal_gap_windows"]),
    )
    percent = float(detector_cfg["tail_percent"])
    metrics = {
        name: {
            segment: _detector_metrics(score, target_error, mask, percent)
            for segment, mask in masks.items()
        }
        for name, score in scores.items()
    }
    development_rows = np.flatnonzero(masks["development"])
    development_subblocks = max(1, int(detector_cfg.get("development_subblocks", 1)))
    stability: Dict[str, Any] = {}
    for name, score in scores.items():
        block_spearman = [
            _finite_spearman(score, target_error, np.isin(np.arange(score.size), rows))
            for rows in np.array_split(development_rows, development_subblocks)
            if rows.size > 2
        ]
        stability[name] = {
            "development_subblock_spearman": block_spearman,
            "minimum_development_subblock_spearman": float(np.min(block_spearman)),
            "mean_development_subblock_spearman": float(np.mean(block_spearman)),
        }
    selected = max(
        scores,
        key=lambda name: (
            stability[name]["minimum_development_subblock_spearman"],
            stability[name]["mean_development_subblock_spearman"],
            metrics[name]["development"]["top20_recall"],
        ),
    )
    legacy = metrics["legacy_ridge_hardness"]["confirmation"]
    selected_confirm = metrics[selected]["confirmation"]
    gate_cfg = config["gate"]
    gate = {
        "selected": selected,
        "selection_split": "validation development block",
        "confirmation_split": "later validation block after 120-window gap",
        "test_accessed": False,
        "confirm_spearman": selected_confirm["spearman"],
        "confirm_top20_recall": selected_confirm["top20_recall"],
        "legacy_confirm_spearman": legacy["spearman"],
        "legacy_confirm_top20_recall": legacy["top20_recall"],
    }
    gate["passed"] = bool(
        gate["confirm_spearman"] >= float(gate_cfg["detector_confirm_spearman_min"])
        and gate["confirm_top20_recall"] >= float(gate_cfg["detector_confirm_recall_min"])
        and gate["confirm_spearman"] > gate["legacy_confirm_spearman"]
    )
    summary = {
        "selected": selected,
        "target": "mean sample MAE of three fixed-update B1 seeds",
        "features": {"dimensions": int(train_features.shape[1]), "names": list(feature_names)},
        "split_counts": {name: int(np.count_nonzero(mask)) for name, mask in masks.items()},
        "selection_rule": (
            f"maximize minimum Spearman over {development_subblocks} chronological development subblocks; "
            "then mean subblock Spearman and development top20 recall"
        ),
        "stability": stability,
        "metrics": metrics,
        "gate": gate,
    }
    np.savez_compressed(
        output_dir / "detector_scores.npz",
        target_error=target_error,
        development_mask=masks["development"],
        confirmation_mask=masks["confirmation"],
        train_ensemble_disagreement=train_ensemble_disagreement.astype(np.float32),
        **scores,
    )
    _write_json(output_dir / "detector_summary.json", summary)
    train_scores: Dict[str, np.ndarray] = {
        "ensemble_disagreement": train_ensemble_disagreement.astype(np.float32),
        **train_learned_scores,
    }
    for ensemble_weight in blend_weights:
        name = f"hist_gradient_ensemble_blend_e{int(ensemble_weight * 100):02d}"
        train_scores[name] = (
            ensemble_weight * _rank_fraction(train_scores["ensemble_disagreement"])
            + (1.0 - ensemble_weight) * _rank_fraction(train_scores["compact_hist_gradient"])
        ).astype(np.float32)
    train_scores["selected"] = train_scores.get(selected, train_scores["ensemble_disagreement"])
    return target_error, scores, train_scores, summary


def _forecast_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    detector_score: np.ndarray,
    masks: Mapping[str, np.ndarray],
    percent: float,
) -> tuple[Dict[str, Any], np.ndarray]:
    errors = sample_errors(prediction, target)["mae"]
    metrics: Dict[str, Any] = {}
    for segment, mask in masks.items():
        tail = _top_mask(detector_score, mask, percent)
        metrics[segment] = {
            "overall_mae": float(np.mean(errors[mask])),
            "tail_mae": float(np.mean(errors[tail])),
            "overall_mse": float(np.mean(sample_errors(prediction, target)["mse"][mask])),
            "tail_samples": int(np.count_nonzero(tail)),
        }
    return metrics, errors


def _quality_summary(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
    metadata: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    seed = np.concatenate([train_x[seed_rows], train_y[seed_rows]], axis=1)
    synthetic = np.concatenate([synthetic_x, synthetic_y], axis=1)
    rms = np.sqrt(np.mean((synthetic - seed) ** 2, axis=(1, 2)))
    return {
        "samples": int(seed_rows.size),
        "rms_to_seed_mean": float(np.mean(rms)),
        "rms_to_seed_p95": float(np.quantile(rms, 0.95)),
        "future_consistency_mean": float(np.mean(metadata["future_consistency"])),
        "future_consistency_p95": float(np.quantile(metadata["future_consistency"], 0.95)),
        "unique_neighbor_fraction": float(np.unique(metadata["chosen_neighbor_rows"]).size / seed_rows.size),
    }


def _method_slug(mode: str, alpha: float) -> str:
    return f"{mode}_a{int(round(float(alpha) * 100)):02d}"


def _save_synthetic(
    output_dir: Path,
    name: str,
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
    metadata: Mapping[str, np.ndarray],
) -> None:
    path = output_dir / "synthetic" / name
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "synthetic.npz", histories=synthetic_x, futures=synthetic_y, **metadata)
    rows = []
    for position in range(synthetic_x.shape[0]):
        rows.append(
            {
                "synthetic_index": position,
                "seed_row": int(metadata["seed_rows"][position]),
                "chosen_neighbor_row": int(metadata["chosen_neighbor_rows"][position]),
                "alpha": float(metadata["alpha"][position]),
                "future_consistency": float(metadata["future_consistency"][position]),
                "method": name,
            }
        )
    (path / "lineage.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


def _run_forecaster(
    name: str,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    detector_score: np.ndarray,
    masks: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    run_dir: Path,
    auxiliary_x: np.ndarray | None,
    auxiliary_y: np.ndarray | None,
    force: bool,
    auxiliary_weight: float | None = None,
) -> Dict[str, Any]:
    result_path = run_dir / "results.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {name} seed={seed}", flush=True)
    model, training = _train_model(
        train_x,
        train_y,
        config,
        seed,
        auxiliary_x,
        auxiliary_y,
        auxiliary_weight=auxiliary_weight,
    )
    prediction = _predict(model, val_x, int(config["training"]["eval_batch_size"]))
    metrics, errors = _forecast_metrics(
        prediction,
        val_y,
        detector_score,
        masks,
        float(config["detector"]["tail_percent"]),
    )
    torch.save(model.state_dict(), run_dir / "checkpoint.pth")
    np.savez_compressed(run_dir / "predictions.npz", val_pred=prediction, val_sample_mae=errors)
    result = {
        "method": name,
        "seed": int(seed),
        "test_accessed": False,
        "training": training,
        "metrics": metrics,
    }
    _write_json(result_path, result)
    return result


def _relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / control)


def _block_bootstrap(
    control_errors: np.ndarray,
    method_errors: np.ndarray,
    mask: np.ndarray,
    seed: int,
    block_length: int = 120,
    replicates: int = 1000,
) -> Dict[str, float]:
    control = np.asarray(control_errors, dtype=np.float64)[mask]
    method = np.asarray(method_errors, dtype=np.float64)[mask]
    count = control.size
    block = min(int(block_length), count)
    starts = np.arange(count - block + 1)
    blocks_needed = int(np.ceil(count / block))
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(replicates)):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        rows = np.concatenate([np.arange(start, start + block) for start in chosen])[:count]
        values.append(_relative_improvement(float(np.mean(control[rows])), float(np.mean(method[rows]))))
    return {
        "mean_pct": _relative_improvement(float(np.mean(control)), float(np.mean(method))),
        "ci95_low_pct": float(np.quantile(values, 0.025)),
        "ci95_high_pct": float(np.quantile(values, 0.975)),
    }


def _screen_synthesis(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    profile: Mapping[str, np.ndarray],
    detector_score: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    detector_cfg = config["detector"]
    masks = _temporal_masks(
        val_x.shape[0],
        float(detector_cfg["validation_development_fraction"]),
        int(detector_cfg["temporal_gap_windows"]),
    )
    seed_rows = np.flatnonzero(np.asarray(profile["train_hard_tail"], dtype=bool))
    if seed_rows.size == 0:
        raise RuntimeError("No direct-OOF hard seeds were found")

    synthetic: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    quality: Dict[str, Any] = {}
    for mode in config["synthesis"]["selection_modes"]:
        for alpha in config["synthesis"]["alpha_candidates"]:
            name = _method_slug(str(mode), float(alpha))
            synth_x, synth_y, metadata = synthesize_aligned_neighbor_mix(
                train_x,
                train_y,
                seed_rows,
                np.asarray(profile["train_neighbors"], dtype=np.int64),
                alpha=float(alpha),
                selection=str(mode),
            )
            synthetic[name] = (synth_x, synth_y)
            quality[name] = _quality_summary(train_x, train_y, seed_rows, synth_x, synth_y, metadata)
            _save_synthetic(output_dir, name, synth_x, synth_y, metadata)

    selection_seed = int(config["experiment"]["selection_seed"])
    selection_results = {
        "real_only": _run_forecaster(
            "real_only",
            selection_seed,
            train_x,
            train_y,
            val_x,
            val_y,
            detector_score,
            masks,
            config,
            output_dir / "selection" / "real_only",
            None,
            None,
            force,
        ),
        "tail_replay": _run_forecaster(
            "tail_replay",
            selection_seed,
            train_x,
            train_y,
            val_x,
            val_y,
            detector_score,
            masks,
            config,
            output_dir / "selection" / "tail_replay",
            train_x[seed_rows],
            train_y[seed_rows],
            force,
        ),
    }
    for name, (synth_x, synth_y) in synthetic.items():
        selection_results[name] = _run_forecaster(
            name,
            selection_seed,
            train_x,
            train_y,
            val_x,
            val_y,
            detector_score,
            masks,
            config,
            output_dir / "selection" / name,
            synth_x,
            synth_y,
            force,
        )

    real_dev = selection_results["real_only"]["metrics"]["development"]
    candidates = list(synthetic)
    stable = [
        name
        for name in candidates
        if _relative_improvement(
            real_dev["overall_mae"], selection_results[name]["metrics"]["development"]["overall_mae"]
        )
        >= -0.5
    ]
    selection_pool = stable if stable else candidates
    selected = min(
        selection_pool,
        key=lambda name: (
            selection_results[name]["metrics"]["development"]["tail_mae"],
            selection_results[name]["metrics"]["development"]["overall_mae"],
        ),
    )

    confirmation_methods = ("real_only", "tail_replay", selected)
    confirmation_results: Dict[str, Dict[str, Any]] = {name: {} for name in confirmation_methods}
    for seed in [int(value) for value in config["experiment"]["seeds"]]:
        for name in confirmation_methods:
            if name == "real_only":
                aux_x = aux_y = None
            elif name == "tail_replay":
                aux_x, aux_y = train_x[seed_rows], train_y[seed_rows]
            else:
                aux_x, aux_y = synthetic[name]
            confirmation_results[name][str(seed)] = _run_forecaster(
                name,
                seed,
                train_x,
                train_y,
                val_x,
                val_y,
                detector_score,
                masks,
                config,
                output_dir / "confirmation" / name / str(seed),
                aux_x,
                aux_y,
                force,
            )

    aggregate: Dict[str, Any] = {}
    mean_errors: Dict[str, np.ndarray] = {}
    for name in confirmation_methods:
        aggregate[name] = {}
        error_rows = []
        for seed in [str(value) for value in config["experiment"]["seeds"]]:
            with np.load(
                output_dir / "confirmation" / name / seed / "predictions.npz",
                allow_pickle=False,
            ) as bundle:
                error_rows.append(np.asarray(bundle["val_sample_mae"], dtype=np.float32))
        mean_errors[name] = np.mean(np.stack(error_rows, axis=0), axis=0)
        for segment in ("development", "confirmation"):
            aggregate[name][segment] = {}
            for metric in ("overall_mae", "tail_mae"):
                values = np.asarray(
                    [
                        confirmation_results[name][seed]["metrics"][segment][metric]
                        for seed in [str(value) for value in config["experiment"]["seeds"]]
                    ],
                    dtype=np.float64,
                )
                aggregate[name][segment][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "by_seed": {
                        seed: float(value)
                        for seed, value in zip([str(value) for value in config["experiment"]["seeds"]], values)
                    },
                }

    confirmation_tail = _top_mask(
        detector_score,
        masks["confirmation"],
        float(detector_cfg["tail_percent"]),
    )
    selected_tail_values = aggregate[selected]["confirmation"]["tail_mae"]["by_seed"]
    real_tail_values = aggregate["real_only"]["confirmation"]["tail_mae"]["by_seed"]
    positive_seeds = sum(
        selected_tail_values[seed] < real_tail_values[seed]
        for seed in selected_tail_values
    )
    comparisons = {}
    for control in ("real_only", "tail_replay"):
        comparisons[control] = {
            "overall_mae_pct": _relative_improvement(
                aggregate[control]["confirmation"]["overall_mae"]["mean"],
                aggregate[selected]["confirmation"]["overall_mae"]["mean"],
            ),
            "tail_mae_pct": _relative_improvement(
                aggregate[control]["confirmation"]["tail_mae"]["mean"],
                aggregate[selected]["confirmation"]["tail_mae"]["mean"],
            ),
            "tail_block_bootstrap": _block_bootstrap(
                mean_errors[control],
                mean_errors[selected],
                confirmation_tail,
                seed=17000 + sum(ord(char) for char in control),
            ),
        }
    gate_cfg = config["gate"]
    gate = {
        "selected": selected,
        "test_accessed": False,
        "tail_mae_improvement_vs_real_pct": comparisons["real_only"]["tail_mae_pct"],
        "overall_mae_improvement_vs_real_pct": comparisons["real_only"]["overall_mae_pct"],
        "tail_mae_improvement_vs_replay_pct": comparisons["tail_replay"]["tail_mae_pct"],
        "positive_seeds_vs_real": int(positive_seeds),
    }
    gate["passed"] = bool(
        gate["tail_mae_improvement_vs_real_pct"]
        >= float(gate_cfg["synthesis_confirm_tail_mae_improvement_vs_real_min_pct"])
        and gate["overall_mae_improvement_vs_real_pct"]
        >= float(gate_cfg["synthesis_confirm_overall_mae_improvement_vs_real_min_pct"])
        and gate["tail_mae_improvement_vs_replay_pct"]
        >= float(gate_cfg["synthesis_confirm_tail_mae_improvement_vs_replay_min_pct"])
        and gate["positive_seeds_vs_real"] >= int(gate_cfg["positive_seeds_vs_real_min"])
    )
    summary = {
        "train_hard_seed_count": int(seed_rows.size),
        "selection": {
            "seed": selection_seed,
            "split": "validation development block",
            "stable_candidates": stable,
            "selected": selected,
            "results": selection_results,
        },
        "quality": quality,
        "confirmation": {
            "split": "later validation block after temporal gap",
            "seeds": [int(value) for value in config["experiment"]["seeds"]],
            "aggregate": aggregate,
            "comparisons": comparisons,
        },
        "gate": gate,
    }
    _write_json(output_dir / "synthesis_summary.json", summary)
    return summary


def _weight_slug(weight: float) -> str:
    return f"w{int(round(float(weight) * 10000)):04d}"


def _screen_synthesis_v2(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    profile: Mapping[str, np.ndarray],
    detector_score: np.ndarray,
    train_detector_scores: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    output_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    """Screen seed sources and auxiliary weights after protecting real exposure."""

    detector_cfg = config["detector"]
    synth_cfg = config["synthesis"]
    masks = _temporal_masks(
        val_x.shape[0],
        float(detector_cfg["validation_development_fraction"]),
        int(detector_cfg["temporal_gap_windows"]),
    )
    valid_retrieval = np.asarray(profile["train_valid_retrieval"], dtype=bool)
    seed_masks: Dict[str, np.ndarray] = {}
    for source in synth_cfg["seed_sources"]:
        if source == "direct_oof_hard":
            seed_masks[source] = np.asarray(profile["train_hard_tail"], dtype=bool)
        elif source == "ensemble_disagreement":
            seed_masks[source] = _top_mask(
                np.asarray(train_detector_scores["ensemble_disagreement"], dtype=np.float32),
                valid_retrieval,
                float(detector_cfg["tail_percent"]),
            )
        elif source == "selected_detector":
            seed_masks[source] = _top_mask(
                np.asarray(train_detector_scores["selected"], dtype=np.float32),
                valid_retrieval,
                float(detector_cfg["tail_percent"]),
            )
        else:
            raise ValueError(f"Unknown train seed source: {source}")
    seed_rows_by_source = {source: np.flatnonzero(mask) for source, mask in seed_masks.items()}
    if any(rows.size == 0 for rows in seed_rows_by_source.values()):
        raise RuntimeError("At least one configured seed source selected no training rows")

    auxiliary_sets: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    method_kind: Dict[str, str] = {}
    quality: Dict[str, Any] = {}
    for source, seed_rows in seed_rows_by_source.items():
        replay_name = f"{source}_replay"
        auxiliary_sets[replay_name] = (train_x[seed_rows], train_y[seed_rows])
        method_kind[replay_name] = "replay"
        configured_target_modes = synth_cfg.get("target_modes")
        target_modes = configured_target_modes or ["mixed_future"]
        for mode in synth_cfg["selection_modes"]:
            for target_mode in target_modes:
                for alpha in synth_cfg["alpha_candidates"]:
                    name = f"{source}_{_method_slug(str(mode), float(alpha))}"
                    if configured_target_modes is not None:
                        name = f"{name}_{target_mode}"
                    synth_x, synth_y, metadata = synthesize_aligned_neighbor_mix(
                        train_x,
                        train_y,
                        seed_rows,
                        np.asarray(profile["train_neighbors"], dtype=np.int64),
                        alpha=float(alpha),
                        selection=str(mode),
                        target_mode=str(target_mode),
                    )
                    auxiliary_sets[name] = (synth_x, synth_y)
                    method_kind[name] = "synthesis"
                    quality[name] = _quality_summary(train_x, train_y, seed_rows, synth_x, synth_y, metadata)
                    quality[name]["target_mode"] = str(target_mode)
                    _save_synthetic(output_dir, name, synth_x, synth_y, metadata)

    selection_seed = int(config["experiment"]["selection_seed"])
    selection_results: Dict[str, Any] = {
        "real_only": _run_forecaster(
            "real_only",
            selection_seed,
            train_x,
            train_y,
            val_x,
            val_y,
            detector_score,
            masks,
            config,
            output_dir / "selection" / "real_only",
            None,
            None,
            force,
        )
    }
    candidate_spec: Dict[str, Dict[str, Any]] = {}
    weights = [float(value) for value in synth_cfg["auxiliary_loss_weight_candidates"]]
    for base_name, (auxiliary_x, auxiliary_y) in auxiliary_sets.items():
        for weight in weights:
            name = f"{base_name}_{_weight_slug(weight)}"
            candidate_spec[name] = {
                "base_name": base_name,
                "kind": method_kind[base_name],
                "weight": weight,
            }
            selection_results[name] = _run_forecaster(
                name,
                selection_seed,
                train_x,
                train_y,
                val_x,
                val_y,
                detector_score,
                masks,
                config,
                output_dir / "selection" / name,
                auxiliary_x,
                auxiliary_y,
                force,
                auxiliary_weight=weight,
            )

    real_dev = selection_results["real_only"]["metrics"]["development"]

    def stable_candidates(kind: str) -> list[str]:
        candidates = [name for name, spec in candidate_spec.items() if spec["kind"] == kind]
        stable = [
            name
            for name in candidates
            if _relative_improvement(
                real_dev["overall_mae"],
                selection_results[name]["metrics"]["development"]["overall_mae"],
            )
            >= -0.5
        ]
        return stable if stable else candidates

    synthesis_pool = stable_candidates("synthesis")
    replay_pool = stable_candidates("replay")
    selected_synthesis = min(
        synthesis_pool,
        key=lambda name: (
            selection_results[name]["metrics"]["development"]["tail_mae"],
            selection_results[name]["metrics"]["development"]["overall_mae"],
        ),
    )
    selected_replay = min(
        replay_pool,
        key=lambda name: (
            selection_results[name]["metrics"]["development"]["tail_mae"],
            selection_results[name]["metrics"]["development"]["overall_mae"],
        ),
    )

    confirmation_methods = ("real_only", selected_replay, selected_synthesis)
    confirmation_results: Dict[str, Dict[str, Any]] = {name: {} for name in confirmation_methods}
    for seed in [int(value) for value in config["experiment"]["seeds"]]:
        for name in confirmation_methods:
            if name == "real_only":
                auxiliary_x = auxiliary_y = None
                weight = None
            else:
                spec = candidate_spec[name]
                auxiliary_x, auxiliary_y = auxiliary_sets[str(spec["base_name"])]
                weight = float(spec["weight"])
            confirmation_results[name][str(seed)] = _run_forecaster(
                name,
                seed,
                train_x,
                train_y,
                val_x,
                val_y,
                detector_score,
                masks,
                config,
                output_dir / "confirmation" / name / str(seed),
                auxiliary_x,
                auxiliary_y,
                force,
                auxiliary_weight=weight,
            )

    seeds = [str(value) for value in config["experiment"]["seeds"]]
    aggregate: Dict[str, Any] = {}
    mean_errors: Dict[str, np.ndarray] = {}
    for name in confirmation_methods:
        error_rows = []
        for seed in seeds:
            with np.load(
                output_dir / "confirmation" / name / seed / "predictions.npz",
                allow_pickle=False,
            ) as bundle:
                error_rows.append(np.asarray(bundle["val_sample_mae"], dtype=np.float32))
        mean_errors[name] = np.mean(np.stack(error_rows, axis=0), axis=0)
        aggregate[name] = {}
        for segment in ("development", "confirmation"):
            aggregate[name][segment] = {}
            for metric in ("overall_mae", "tail_mae"):
                values = np.asarray(
                    [confirmation_results[name][seed]["metrics"][segment][metric] for seed in seeds],
                    dtype=np.float64,
                )
                aggregate[name][segment][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "by_seed": {seed: float(value) for seed, value in zip(seeds, values)},
                }

    confirmation_tail = _top_mask(
        detector_score,
        masks["confirmation"],
        float(detector_cfg["tail_percent"]),
    )
    selected_tail = aggregate[selected_synthesis]["confirmation"]["tail_mae"]["by_seed"]
    real_tail = aggregate["real_only"]["confirmation"]["tail_mae"]["by_seed"]
    positive_seeds = sum(selected_tail[seed] < real_tail[seed] for seed in seeds)
    comparisons = {}
    for control in ("real_only", selected_replay):
        comparisons[control] = {
            "overall_mae_pct": _relative_improvement(
                aggregate[control]["confirmation"]["overall_mae"]["mean"],
                aggregate[selected_synthesis]["confirmation"]["overall_mae"]["mean"],
            ),
            "tail_mae_pct": _relative_improvement(
                aggregate[control]["confirmation"]["tail_mae"]["mean"],
                aggregate[selected_synthesis]["confirmation"]["tail_mae"]["mean"],
            ),
            "tail_block_bootstrap": _block_bootstrap(
                mean_errors[control],
                mean_errors[selected_synthesis],
                confirmation_tail,
                seed=18000 + sum(ord(char) for char in control),
            ),
        }
    gate_cfg = config["gate"]
    gate = {
        "selected_synthesis": selected_synthesis,
        "selected_replay_control": selected_replay,
        "test_accessed": False,
        "tail_mae_improvement_vs_real_pct": comparisons["real_only"]["tail_mae_pct"],
        "overall_mae_improvement_vs_real_pct": comparisons["real_only"]["overall_mae_pct"],
        "tail_mae_improvement_vs_replay_pct": comparisons[selected_replay]["tail_mae_pct"],
        "positive_seeds_vs_real": int(positive_seeds),
    }
    gate["passed"] = bool(
        gate["tail_mae_improvement_vs_real_pct"]
        >= float(gate_cfg["synthesis_confirm_tail_mae_improvement_vs_real_min_pct"])
        and gate["overall_mae_improvement_vs_real_pct"]
        >= float(gate_cfg["synthesis_confirm_overall_mae_improvement_vs_real_min_pct"])
        and gate["tail_mae_improvement_vs_replay_pct"]
        >= float(gate_cfg["synthesis_confirm_tail_mae_improvement_vs_replay_min_pct"])
        and gate["positive_seeds_vs_real"] >= int(gate_cfg["positive_seeds_vs_real_min"])
    )
    sources = list(seed_masks)
    overlap = None
    if len(sources) == 2:
        intersection = np.count_nonzero(seed_masks[sources[0]] & seed_masks[sources[1]])
        union = np.count_nonzero(seed_masks[sources[0]] | seed_masks[sources[1]])
        overlap = {
            "sources": sources,
            "intersection": int(intersection),
            "jaccard": float(intersection / union) if union else 0.0,
        }
    summary = {
        "seed_sources": {
            source: int(rows.size) for source, rows in seed_rows_by_source.items()
        },
        "seed_source_overlap": overlap,
        "selection": {
            "seed": selection_seed,
            "split": "validation development block",
            "selected_synthesis": selected_synthesis,
            "selected_replay_control": selected_replay,
            "candidate_spec": candidate_spec,
            "results": selection_results,
        },
        "quality": quality,
        "confirmation": {
            "split": "later validation block after temporal gap",
            "seeds": [int(value) for value in config["experiment"]["seeds"]],
            "aggregate": aggregate,
            "comparisons": comparisons,
        },
        "gate": gate,
    }
    _write_json(output_dir / "synthesis_summary.json", summary)
    return summary


def _git_state() -> Dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"error": str(exc)}


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"]["torch_num_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    output_dir = (
        _resolve_project_path(str(config["output"]["root"]))
        / str(config["experiment"]["id"])
        / config_hash
    )
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not cli.force:
        print(f"Reusing completed optimization screen: {summary_path}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    args = _data_args(config)
    train_dataset, _ = data_provider(args, "train")
    val_dataset, _ = data_provider(args, "val")
    train_x, train_y, train_starts = collect_windows(train_dataset)
    val_x, val_y, val_starts = collect_windows(val_dataset)
    profile_path = _resolve_project_path(str(config["base_artifacts"]["profile"]))
    base_experiment = _resolve_project_path(str(config["base_artifacts"]["experiment"]))
    with np.load(profile_path, allow_pickle=False) as bundle:
        profile = {key: np.asarray(bundle[key]) for key in bundle.files}
    if profile["train_oof_errors"].shape[0] != train_x.shape[0]:
        raise RuntimeError("Base tail profile does not align with the current train split")
    if profile["val_hardness"].shape[0] != val_x.shape[0]:
        raise RuntimeError("Base tail profile does not align with the current validation split")

    provenance = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "config": str(cli.config.resolve()),
        "git": _git_state(),
        "test_split_loaded": False,
        "base_profile": str(profile_path),
        "base_experiment": str(base_experiment),
        "split_sizes": {"train": int(train_x.shape[0]), "validation": int(val_x.shape[0])},
        "split_start_offsets": {"train": int(train_starts[0]), "validation": int(val_starts[0])},
    }
    _write_json(output_dir / "provenance.json", provenance)

    _, detector_scores, train_detector_scores, detector_summary = _screen_detectors(
        train_x,
        train_y,
        val_x,
        val_y,
        profile,
        base_experiment,
        config,
        output_dir,
    )
    selected_detector = str(detector_summary["selected"])
    if "seed_sources" in config["synthesis"]:
        synthesis_summary = _screen_synthesis_v2(
            train_x,
            train_y,
            val_x,
            val_y,
            profile,
            detector_scores[selected_detector],
            train_detector_scores,
            config,
            output_dir,
            cli.force,
        )
    else:
        synthesis_summary = _screen_synthesis(
            train_x,
            train_y,
            val_x,
            val_y,
            profile,
            detector_scores[selected_detector],
            config,
            output_dir,
            cli.force,
        )
    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "status": "OBSERVED",
        "test_accessed": False,
        "detector": detector_summary,
        "synthesis": synthesis_summary,
        "next_stage_gate": bool(detector_summary["gate"]["passed"] and synthesis_summary["gate"]["passed"]),
        "artifacts": {
            "resolved_config": "resolved_config.yaml",
            "provenance": "provenance.json",
            "detector_summary": "detector_summary.json",
            "synthesis_summary": "synthesis_summary.json",
        },
    }
    _write_json(summary_path, summary)
    print(json.dumps(_json_ready({
        "detector_gate": detector_summary["gate"],
        "synthesis_gate": synthesis_summary["gate"],
        "next_stage_gate": summary["next_stage_gate"],
    }), indent=2, ensure_ascii=False))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
