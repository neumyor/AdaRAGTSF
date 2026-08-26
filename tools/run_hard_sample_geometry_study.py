#!/usr/bin/env python3
"""Cross-model/cross-dataset study of hard time-series sample geometry.

The forecasting error is used only as a held-out outcome.  Neither RAG output
nor validation labels enter data features, model-behavior features, internal
representations, or label-free training-manifold diagnostics.  A separately
marked oracle transition-novelty diagnostic uses the validation future only for
retrospective interpretation and is never included in a discovery probe.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from models import PatchTST, SegRNN, TSMixer
from tools.tail_synthesis_utils import build_tail_detector_features, collect_windows


EPS = 1.0e-6
SUPPORTED_MODELS = ("TSMixer", "PatchTST", "SegRNN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study hard-sample geometry without RAG")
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


def _data_args(dataset: Mapping[str, Any], config: Mapping[str, Any]) -> SimpleNamespace:
    values = {**dataset, **config["window"]}
    values.update(
        batch_size=int(config["training"]["batch_size"]),
        num_workers=0,
        augmentation_ratio=0.0,
    )
    return SimpleNamespace(**values)


def _model_args(model_name: str, channels: int, config: Mapping[str, Any]) -> SimpleNamespace:
    values = {
        "task_name": "long_term_forecast",
        "seq_len": int(config["window"]["seq_len"]),
        "pred_len": int(config["window"]["pred_len"]),
        "enc_in": int(channels),
        **config["models"][model_name],
    }
    return SimpleNamespace(**values)


def build_model(model_name: str, channels: int, config: Mapping[str, Any]) -> torch.nn.Module:
    args = _model_args(model_name, channels, config)
    if model_name == "TSMixer":
        return TSMixer.Model(args).float()
    if model_name == "PatchTST":
        return PatchTST.Model(args).float()
    if model_name == "SegRNN":
        return SegRNN.Model(args).float()
    raise ValueError(f"Unsupported model: {model_name}")


def forward_with_representation(
    model_name: str,
    model: torch.nn.Module,
    histories: torch.Tensor,
    pool_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact forecast and a compact pre-head internal representation."""

    batch = histories.shape[0]
    if model_name == "TSMixer":
        hidden = histories
        for block in model.model:
            hidden = block(hidden)
        prediction = model.projection(hidden.transpose(1, 2)).transpose(1, 2)
        pooled = torch.nn.functional.adaptive_avg_pool1d(
            hidden.transpose(1, 2), int(pool_bins)
        )
        representation = pooled.reshape(batch, -1)
        return prediction[:, -model.pred_len :, :], representation

    if model_name == "PatchTST":
        means = histories.mean(1, keepdim=True).detach()
        normalized = histories - means
        stdev = torch.sqrt(torch.var(normalized, dim=1, keepdim=True, unbiased=False) + 1.0e-5)
        normalized = normalized / stdev
        encoded, variables = model.patch_embedding(normalized.permute(0, 2, 1))
        encoded, _ = model.encoder(encoded)
        encoded = encoded.reshape(batch, variables, encoded.shape[-2], encoded.shape[-1])
        representation = encoded.mean(dim=2).reshape(batch, -1)
        head_input = encoded.permute(0, 1, 3, 2)
        prediction = model.head(head_input).permute(0, 2, 1)
        prediction = prediction * stdev[:, 0, :].unsqueeze(1)
        prediction = prediction + means[:, 0, :].unsqueeze(1)
        return prediction[:, -model.pred_len :, :], representation

    if model_name == "SegRNN":
        sequence_last = histories[:, -1:, :].detach()
        normalized = (histories - sequence_last).permute(0, 2, 1)
        embedded = model.valueEmbedding(
            normalized.reshape(-1, model.seg_num_x, model.seg_len)
        )
        _, hidden = model.rnn(embedded)
        representation = hidden.squeeze(0).reshape(batch, model.enc_in, model.d_model).reshape(batch, -1)
        positional = torch.cat(
            [
                model.pos_emb.unsqueeze(0).repeat(model.enc_in, 1, 1),
                model.channel_emb.unsqueeze(1).repeat(1, model.seg_num_y, 1),
            ],
            dim=-1,
        ).view(-1, 1, model.d_model).repeat(batch, 1, 1)
        _, decoded_hidden = model.rnn(
            positional,
            hidden.repeat(1, 1, model.seg_num_y).view(1, -1, model.d_model),
        )
        prediction = model.predict(decoded_hidden).view(-1, model.enc_in, model.pred_len)
        prediction = prediction.permute(0, 2, 1) + sequence_last
        return prediction[:, -model.pred_len :, :], representation

    raise ValueError(f"Unsupported model: {model_name}")


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _cycle_rows(
    order: np.ndarray,
    cursor: int,
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    pieces = []
    remaining = int(size)
    while remaining:
        take = min(remaining, order.size - cursor)
        pieces.append(order[cursor : cursor + take])
        remaining -= take
        cursor += take
        if cursor == order.size:
            order = rng.permutation(order.size)
            cursor = 0
    return np.concatenate(pieces), order, cursor


def predict_and_represent(
    model_name: str,
    model: torch.nn.Module,
    histories: np.ndarray,
    batch_size: int,
    pool_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    representations = []
    with torch.no_grad():
        for start in range(0, histories.shape[0], int(batch_size)):
            batch = torch.from_numpy(histories[start : start + int(batch_size)]).float()
            prediction, representation = forward_with_representation(
                model_name, model, batch, int(pool_bins)
            )
            predictions.append(prediction.detach().cpu().numpy().astype(np.float32))
            representations.append(representation.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(predictions), np.concatenate(representations)


def train_or_load_seed(
    dataset_name: str,
    model_name: str,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
    force: bool,
) -> Dict[str, np.ndarray]:
    run_dir = output_dir / "runs" / dataset_name / model_name / str(seed)
    artifact_path = run_dir / "artifacts.npz"
    if artifact_path.exists() and not force:
        with np.load(artifact_path, allow_pickle=False) as bundle:
            return {name: np.asarray(bundle[name], dtype=np.float32) for name in bundle.files}

    run_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(seed)
    model = build_model(model_name, train_x.shape[2], config)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    batch_size = int(config["training"]["batch_size"])
    updates = int(np.ceil(train_x.shape[0] / batch_size) * int(config["training"]["epochs"]))
    rng = np.random.default_rng(int(seed) + 101)
    order = rng.permutation(train_x.shape[0])
    cursor = 0
    losses = []
    started = perf_counter()
    model.train()
    for _ in range(updates):
        rows, order, cursor = _cycle_rows(order, cursor, batch_size, rng)
        batch_x = torch.from_numpy(train_x[rows]).float()
        batch_y = torch.from_numpy(train_y[rows]).float()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch_x, None, None, None)
        loss = torch.mean((prediction - batch_y) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    evaluation_batch = int(config["training"]["eval_batch_size"])
    pool_bins = int(config["analysis"]["representation_pool_bins"])
    _, train_representation = predict_and_represent(
        model_name, model, train_x, evaluation_batch, pool_bins
    )
    validation_prediction, validation_representation = predict_and_represent(
        model_name, model, validation_x, evaluation_batch, pool_bins
    )
    torch.save(model.state_dict(), run_dir / "checkpoint.pth")
    np.savez_compressed(
        artifact_path,
        validation_prediction=validation_prediction,
        train_representation=train_representation,
        validation_representation=validation_representation,
    )
    _write_json(
        run_dir / "training.json",
        {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "updates": updates,
            "epochs": int(config["training"]["epochs"]),
            "full_real_train_windows": int(train_x.shape[0]),
            "final_100_mse": float(np.mean(losses[-100:])),
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "wall_seconds": float(perf_counter() - started),
            "test_accessed": False,
        },
    )
    return {
        "validation_prediction": validation_prediction,
        "train_representation": train_representation,
        "validation_representation": validation_representation,
    }


def temporal_masks(count: int, development_fraction: float, gap: int) -> Dict[str, np.ndarray]:
    split = int(round(count * float(development_fraction)))
    left = int(gap) // 2
    right = int(gap) - left
    development = np.zeros(count, dtype=bool)
    confirmation = np.zeros(count, dtype=bool)
    development[: split - left] = True
    confirmation[split + right :] = True
    if min(np.count_nonzero(development), np.count_nonzero(confirmation)) < 100:
        raise ValueError("Temporal blocks are too small")
    return {"development": development, "confirmation": confirmation}


def top_percent_mask(values: np.ndarray, segment: np.ndarray, percent: float) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(segment, dtype=bool) & np.isfinite(values))
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    output = np.zeros(values.shape[0], dtype=bool)
    output[rows[np.argsort(values[rows])[-count:]]] = True
    return output


def scale_floor_from_train(histories: np.ndarray, quantile: float = 0.20) -> np.ndarray:
    """Return train-only channel floors with a dataset-level safeguard.

    Some multivariate datasets contain channels that are constant for long stretches.  A
    per-channel floor alone can therefore be almost zero and turn harmless deviations into
    enormous normalized values.  The shared floor keeps relative-shape features finite while
    still allowing naturally high-variance channels to use their own training distribution.
    """

    window_scales = histories.std(axis=1)
    channel_floor = np.quantile(window_scales, float(quantile), axis=0)
    shared_floor = float(np.quantile(window_scales, float(quantile)))
    return np.clip(np.maximum(channel_floor, shared_floor), 1.0e-4, None).astype(np.float32)


def sample_standardized_mae(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Sample difficulty aligned with the forecast loss in standardized dataset space."""

    return np.mean(np.abs(prediction - target), axis=(1, 2)).astype(np.float32)


def normalized_future_transition(
    histories: np.ndarray,
    futures: np.ndarray,
    scale_floor: np.ndarray,
) -> np.ndarray:
    scale = np.maximum(histories.std(axis=1), scale_floor[None, :])
    transition = (futures - histories[:, -1:, :]) / scale[:, None, :]
    return transition.reshape(histories.shape[0], -1).astype(np.float32)


def universal_data_properties(
    histories: np.ndarray,
    pred_len: int,
    scale_floor: np.ndarray,
    seasonal_lag: int = 24,
) -> Dict[str, np.ndarray]:
    """Dataset-agnostic, interpretable history properties aggregated over channels."""

    x = np.asarray(histories, dtype=np.float32)
    steps = x.shape[1]
    channels = x.shape[2]
    lag = min(int(seasonal_lag), steps - 1)
    raw_scale = x.std(axis=1)
    scale = np.maximum(raw_scale, scale_floor[None, :])
    mean = x.mean(axis=1)
    first = x[:, 0, :]
    last = x[:, -1, :]
    differences = np.diff(x, axis=1)
    recent_steps = min(lag, steps // 2)
    recent = x[:, -recent_steps:, :]
    previous = x[:, -2 * recent_steps : -recent_steps, :]
    time = np.arange(steps, dtype=np.float32)
    centered = time - time.mean()
    slope = np.sum((x - mean[:, None, :]) * centered[None, :, None], axis=1)
    slope /= float(np.sum(centered * centered))

    def lag_corr(offset: int) -> np.ndarray:
        left_values = x[:, :-offset, :]
        right_values = x[:, offset:, :]
        left_values = left_values - left_values.mean(axis=1, keepdims=True)
        right_values = right_values - right_values.mean(axis=1, keepdims=True)
        numerator = np.mean(left_values * right_values, axis=1)
        denominator = np.maximum(left_values.std(axis=1) * right_values.std(axis=1), EPS)
        return numerator / denominator

    horizon = np.arange(1, int(pred_len) + 1, dtype=np.float32)[None, :, None]
    last_forecast = np.repeat(last[:, None, :], int(pred_len), axis=1)
    seasonal_rows = np.arange(int(pred_len)) % lag
    seasonal_forecast = x[:, -lag:, :][:, seasonal_rows, :]
    trend_forecast = last[:, None, :] + slope[:, None, :] * horizon
    proxy = np.stack([last_forecast, seasonal_forecast, trend_forecast], axis=1)

    centered_x = (x - mean[:, None, :]) / scale[:, None, :]
    if channels > 1:
        correlation = np.einsum("ntc,ntd->ncd", centered_x, centered_x) / float(steps)
        diagonal = np.arange(channels)
        correlation[:, diagonal, diagonal] = 0.0
        channel_correlation = np.sum(np.abs(correlation), axis=(1, 2)) / float(channels * (channels - 1))
        covariance = np.einsum("ntc,ntd->ncd", centered_x, centered_x) / float(steps)
        eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
        probability = eigenvalues / np.maximum(eigenvalues.sum(axis=1, keepdims=True), EPS)
        effective_rank = np.exp(-np.sum(probability * np.log(np.maximum(probability, EPS)), axis=1))
        effective_rank /= float(channels)
    else:
        channel_correlation = np.zeros(x.shape[0], dtype=np.float32)
        effective_rank = np.ones(x.shape[0], dtype=np.float32)

    spectrum = np.abs(np.fft.rfft(x - mean[:, None, :], axis=1))[:, 1:, :] ** 2
    spectrum_probability = spectrum / np.maximum(spectrum.sum(axis=1, keepdims=True), EPS)
    spectral_entropy = -np.sum(
        spectrum_probability * np.log(np.maximum(spectrum_probability, EPS)), axis=1
    ) / np.log(max(2, spectrum.shape[1]))

    properties = {
        "level_magnitude": np.mean(np.abs(mean), axis=1),
        "within_window_scale": np.mean(raw_scale, axis=1),
        "range_over_scale": np.mean((x.max(axis=1) - x.min(axis=1)) / scale, axis=1),
        "endpoint_displacement": np.sqrt(np.mean(((last - first) / scale) ** 2, axis=1)),
        "trend_strength": np.sqrt(np.mean((slope * float(pred_len) / scale) ** 2, axis=1)),
        "roughness": np.mean(differences.std(axis=1) / scale, axis=1),
        "recent_level_shift": np.sqrt(
            np.mean(((recent.mean(axis=1) - previous.mean(axis=1)) / scale) ** 2, axis=1)
        ),
        "recent_scale_change": np.mean(
            np.abs(
                np.log(
                    np.maximum(recent.std(axis=1), scale_floor[None, :])
                    / np.maximum(previous.std(axis=1), scale_floor[None, :])
                )
            ),
            axis=1,
        ),
        "acf1": np.mean(lag_corr(1), axis=1),
        "seasonal_acf": np.mean(lag_corr(lag), axis=1),
        "seasonal_gap": np.sqrt(np.mean(((last - x[:, -lag - 1, :]) / scale) ** 2, axis=1)),
        "proxy_forecast_disagreement": np.mean(proxy.std(axis=1) / scale[:, None, :], axis=(1, 2)),
        "maximum_jump": np.max(np.abs(differences) / scale[:, None, :], axis=(1, 2)),
        "spectral_entropy": np.mean(spectral_entropy, axis=1),
        "channel_correlation": channel_correlation,
        "channel_effective_rank": effective_rank,
        "flat_channel_fraction": np.mean(raw_scale <= scale_floor[None, :], axis=1),
    }
    return {name: np.nan_to_num(value, nan=0.0, posinf=1.0e4, neginf=-1.0e4).astype(np.float32) for name, value in properties.items()}


def model_behavior_properties(
    histories: np.ndarray,
    predictions: np.ndarray,
    scale_floor: np.ndarray,
) -> Dict[str, np.ndarray]:
    mean_prediction = predictions.mean(axis=0)
    history_mean = histories.mean(axis=1)
    scale = np.maximum(histories.std(axis=1), scale_floor[None, :])
    normalized = (mean_prediction - history_mean[:, None, :]) / scale[:, None, :]
    differences = np.diff(mean_prediction, axis=1) / scale[:, None, :]
    horizon = mean_prediction.shape[1]
    trend = (mean_prediction[:, -1, :] - mean_prediction[:, 0, :]) / scale
    seed_disagreement = np.mean(predictions.std(axis=0) / scale[:, None, :], axis=(1, 2))
    return {
        "forecast_magnitude": np.mean(np.abs(normalized), axis=(1, 2)).astype(np.float32),
        "forecast_variation": np.mean(np.std(normalized, axis=1), axis=1).astype(np.float32),
        "forecast_trend": np.sqrt(np.mean((trend / max(1, horizon - 1)) ** 2, axis=1)).astype(np.float32),
        "forecast_roughness": np.mean(np.std(differences, axis=1), axis=1).astype(np.float32),
        "departure_from_last": np.mean(
            np.abs((mean_prediction - histories[:, -1:, :]) / scale[:, None, :]), axis=(1, 2)
        ).astype(np.float32),
        "seed_disagreement": seed_disagreement.astype(np.float32),
    }


def fit_manifold_properties(
    reference_features: np.ndarray,
    query_features: np.ndarray,
    reference_transition: np.ndarray,
    query_transition: np.ndarray,
    dimensions: int,
    neighbors: int,
    reference_sample: int,
    seed: int,
) -> tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float | int]]:
    """Measure density, off-manifold distance, ambiguity, and oracle transition novelty."""

    scaler = StandardScaler().fit(reference_features)
    reference_scaled = scaler.transform(reference_features).astype(np.float32)
    query_scaled = scaler.transform(query_features).astype(np.float32)
    count = min(int(dimensions), reference_scaled.shape[0] - 1, reference_scaled.shape[1])
    projector = PCA(n_components=count, whiten=True, svd_solver="randomized", random_state=int(seed))
    reference_embedding = projector.fit_transform(reference_scaled).astype(np.float32)
    query_embedding = projector.transform(query_scaled).astype(np.float32)

    k = min(int(neighbors), reference_embedding.shape[0])
    index = NearestNeighbors(n_neighbors=k).fit(reference_embedding)
    query_distances, query_neighbors = index.kneighbors(query_embedding)
    rng = np.random.default_rng(int(seed) + 919)
    reference_rows = rng.choice(
        reference_embedding.shape[0],
        size=min(int(reference_sample), reference_embedding.shape[0]),
        replace=False,
    )
    baseline_index = NearestNeighbors(n_neighbors=min(k + 1, reference_embedding.shape[0])).fit(
        reference_embedding
    )
    baseline_distances, _ = baseline_index.kneighbors(reference_embedding[reference_rows])
    baseline_radius = float(np.median(np.mean(baseline_distances[:, 1:], axis=1)))

    reference_reconstruction = projector.inverse_transform(reference_embedding[reference_rows])
    reference_residual = np.sqrt(
        np.mean((reference_scaled[reference_rows] - reference_reconstruction) ** 2, axis=1)
    )
    residual_scale = float(max(np.median(reference_residual), EPS))
    query_reconstruction = projector.inverse_transform(query_embedding)
    query_residual = np.sqrt(np.mean((query_scaled - query_reconstruction) ** 2, axis=1))

    dispersion = np.empty(query_embedding.shape[0], dtype=np.float32)
    novelty = np.empty(query_embedding.shape[0], dtype=np.float32)
    for start in range(0, query_embedding.shape[0], 256):
        end = min(query_embedding.shape[0], start + 256)
        neighbor_transition = reference_transition[query_neighbors[start:end]]
        center = neighbor_transition.mean(axis=1)
        dispersion[start:end] = np.sqrt(
            np.mean((neighbor_transition - center[:, None, :]) ** 2, axis=(1, 2))
        )
        novelty[start:end] = np.sqrt(np.mean((query_transition[start:end] - center) ** 2, axis=1))

    properties = {
        "knn_distance_ratio": (
            np.mean(query_distances, axis=1) / max(baseline_radius, EPS)
        ).astype(np.float32),
        "pca_reconstruction_ratio": (query_residual / residual_scale).astype(np.float32),
        "neighbor_future_dispersion": dispersion,
        "coordinate_norm": np.sqrt(np.mean(query_embedding * query_embedding, axis=1)).astype(np.float32),
        "oracle_transition_novelty": novelty,
    }
    view = np.zeros((query_embedding.shape[0], 2), dtype=np.float32)
    view[:, : min(2, count)] = query_embedding[:, : min(2, count)]
    metadata = {
        "dimensions": int(count),
        "explained_variance": float(np.sum(projector.explained_variance_ratio_)),
        "train_knn_radius": baseline_radius,
        "train_reconstruction_residual": residual_scale,
    }
    return properties, view, metadata


def property_statistics(
    properties: Mapping[str, np.ndarray],
    errors: np.ndarray,
    hard_masks: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
    conditional_controls: Mapping[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for name, raw_values in properties.items():
        values = np.asarray(raw_values, dtype=np.float64)
        output[name] = {}
        for segment, mask in masks.items():
            rows = np.flatnonzero(mask & np.isfinite(values) & np.isfinite(errors))
            correlation = float(spearmanr(values[rows], errors[rows]).statistic)
            hard = hard_masks[segment] & mask
            easy = (~hard_masks[segment]) & mask
            scale = float(max(np.std(values[rows]), EPS))
            effect = float((np.mean(values[hard]) - np.mean(values[easy])) / scale)
            output[name][segment] = {
                "spearman_error": correlation if np.isfinite(correlation) else 0.0,
                "hard_standardized_shift": effect,
                "hard_mean": float(np.mean(values[hard])),
                "easy_mean": float(np.mean(values[easy])),
            }
            if conditional_controls is not None:
                control_matrix = np.column_stack(
                    [np.asarray(control)[rows] for control in conditional_controls.values()]
                )
                controlled = partial_spearman(values[rows], errors[rows], control_matrix)
                if name in conditional_controls:
                    controlled = 0.0
                output[name][segment]["basic_data_controlled_spearman_error"] = controlled
        output[name]["temporal_sign_consistent"] = bool(
            output[name]["development"]["spearman_error"]
            * output[name]["confirmation"]["spearman_error"]
            > 0.0
        )
        output[name]["stable_score"] = float(
            min(
                abs(output[name]["development"]["spearman_error"]),
                abs(output[name]["confirmation"]["spearman_error"]),
            )
            if output[name]["temporal_sign_consistent"]
            else 0.0
        )
        if conditional_controls is not None:
            development_controlled = output[name]["development"][
                "basic_data_controlled_spearman_error"
            ]
            confirmation_controlled = output[name]["confirmation"][
                "basic_data_controlled_spearman_error"
            ]
            output[name]["conditional_temporal_sign_consistent"] = bool(
                development_controlled * confirmation_controlled > 0.0
            )
            output[name]["conditional_stable_score"] = float(
                min(abs(development_controlled), abs(confirmation_controlled))
                if output[name]["conditional_temporal_sign_consistent"]
                else 0.0
            )
    return output


def partial_spearman(
    values: np.ndarray,
    errors: np.ndarray,
    controls: np.ndarray,
) -> float:
    """Rank correlation after linearly removing a small set of ranked controls."""

    ranked_values = rankdata(np.asarray(values, dtype=np.float64), method="average")
    ranked_errors = rankdata(np.asarray(errors, dtype=np.float64), method="average")
    ranked_controls = np.column_stack(
        [rankdata(np.asarray(controls)[:, column], method="average") for column in range(controls.shape[1])]
    )
    design = np.column_stack([np.ones(ranked_values.shape[0]), ranked_controls])
    value_residual = ranked_values - design @ np.linalg.lstsq(design, ranked_values, rcond=None)[0]
    error_residual = ranked_errors - design @ np.linalg.lstsq(design, ranked_errors, rcond=None)[0]
    if np.std(value_residual) <= EPS or np.std(error_residual) <= EPS:
        return 0.0
    correlation = float(np.corrcoef(value_residual, error_residual)[0, 1])
    return correlation if np.isfinite(correlation) else 0.0


def probe_block(
    features: np.ndarray,
    hard_masks: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
    hard_percent: float,
) -> Dict[str, float]:
    development_rows = np.flatnonzero(masks["development"])
    confirmation_rows = np.flatnonzero(masks["confirmation"])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=7301),
    )
    model.fit(features[development_rows], hard_masks["development"][development_rows].astype(np.int64))
    score = model.predict_proba(features[confirmation_rows])[:, 1]
    target = hard_masks["confirmation"][confirmation_rows].astype(np.int64)
    top_count = max(1, int(np.ceil(score.size * float(hard_percent) / 100.0)))
    selected = np.argsort(score)[-top_count:]
    return {
        "confirmation_auroc": float(roc_auc_score(target, score)),
        "confirmation_average_precision": float(average_precision_score(target, score)),
        "confirmation_top20_hard_enrichment": float(np.mean(target[selected]) / max(np.mean(target), EPS)),
    }


def _matrix(properties: Mapping[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.column_stack([properties[name] for name in names]).astype(np.float32)


def rank_fraction(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(np.asarray(values), kind="mergesort"), kind="mergesort")
    return order.astype(np.float32) / max(1, values.size - 1)


def hard_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0


def aggregate_essence(
    combinations: Mapping[str, Any],
    statistic: str = "spearman_error",
    excluded: set[str] | None = None,
) -> list[Dict[str, Any]]:
    names = sorted(
        set.intersection(
            *[set(combo["property_statistics"].keys()) for combo in combinations.values()]
        )
    )
    if excluded:
        names = [name for name in names if name not in excluded]
    rows = []
    for name in names:
        development = np.asarray(
            [combo["property_statistics"][name]["development"][statistic] for combo in combinations.values()]
        )
        confirmation = np.asarray(
            [combo["property_statistics"][name]["confirmation"][statistic] for combo in combinations.values()]
        )
        dominant_sign_fraction = float(
            max(np.mean(confirmation > 0.0), np.mean(confirmation < 0.0))
        )
        temporal_stability = float(np.mean(development * confirmation > 0.0))
        median_abs = float(np.median(np.abs(confirmation)))
        rows.append(
            {
                "property": name,
                "development_spearman": development,
                "confirmation_spearman": confirmation,
                "median_abs_confirmation_spearman": median_abs,
                "dominant_cross_combination_sign_fraction": dominant_sign_fraction,
                "temporal_sign_stability_fraction": temporal_stability,
                "universal_score": median_abs * dominant_sign_fraction * temporal_stability,
            }
        )
    return sorted(rows, key=lambda row: row["universal_score"], reverse=True)


def plot_property_heatmap(
    combinations: Mapping[str, Any],
    essence: list[Mapping[str, Any]],
    output_dir: Path,
    top: int,
    statistic: str = "spearman_error",
    filename: str = "property_correlation_heatmap.png",
    title: str = "Held-out Spearman correlation with forecasting difficulty",
) -> None:
    chosen = [str(row["property"]) for row in essence[: int(top)]]
    columns = list(combinations)
    values = np.asarray(
        [
            [
                combinations[column]["property_statistics"][name]["confirmation"][statistic]
                for column in columns
            ]
            for name in chosen
        ],
        dtype=np.float32,
    )
    figure, axis = plt.subplots(figsize=(10.5, max(5.5, 0.31 * len(chosen))))
    image = axis.imshow(values, cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
    axis.set_xticks(np.arange(len(columns)), [column.replace("::", "\n") for column in columns])
    axis.set_yticks(np.arange(len(chosen)), chosen)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Spearman rho")
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_probe_heatmap(combinations: Mapping[str, Any], output_dir: Path) -> None:
    blocks = list(next(iter(combinations.values()))["probes"])
    columns = list(combinations)
    values = np.asarray(
        [
            [combinations[column]["probes"][block]["confirmation_auroc"] for column in columns]
            for block in blocks
        ]
    )
    figure, axis = plt.subplots(figsize=(9.7, 4.8))
    image = axis.imshow(values, cmap="viridis", vmin=0.4, vmax=max(0.8, float(np.max(values))), aspect="auto")
    axis.set_xticks(np.arange(len(columns)), [column.replace("::", "\n") for column in columns])
    axis.set_yticks(np.arange(len(blocks)), blocks)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", color="white")
    axis.set_title("Development-trained linear probes on later confirmation")
    figure.colorbar(image, ax=axis, label="AUROC")
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "block_probe_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_etth1_data_maps(combinations: Mapping[str, Any], output_dir: Path) -> None:
    keys = [key for key in combinations if key.startswith("ETTh1::")]
    if not keys:
        return
    figure, axes = plt.subplots(
        1,
        len(keys),
        figsize=(5.0 * len(keys) + 1.0, 4.4),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for axis, key in zip(np.atleast_1d(axes), keys):
        combo = combinations[key]
        view = np.asarray(combo["data_view"], dtype=np.float32)
        color = rank_fraction(np.asarray(combo["errors"], dtype=np.float32))
        points = axis.scatter(view[:, 0], view[:, 1], c=color, cmap="magma", s=8, alpha=0.65)
        hard = np.asarray(combo["hard_confirmation"], dtype=bool)
        confirmation = np.asarray(combo["confirmation_mask"], dtype=bool)
        shown = hard & confirmation
        axis.scatter(
            view[shown, 0], view[shown, 1], facecolors="none", edgecolors="cyan", s=22, linewidths=0.7
        )
        axis.set_title(key.replace("::", " × "))
        axis.set_xlabel("shared data-manifold PC1")
        axis.set_ylabel("PC2")
    figure.colorbar(
        points,
        ax=np.atleast_1d(axes).tolist(),
        label="within-combination error percentile",
        shrink=0.82,
        pad=0.02,
    )
    figure.suptitle("Same ETTh1 data space, different forecasting models")
    figure.savefig(output_dir / "figures" / "etth1_cross_model_data_maps.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_latent_maps(combinations: Mapping[str, Any], output_dir: Path) -> None:
    keys = list(combinations)
    rows = 2
    columns = int(np.ceil(len(keys) / rows))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.0 * columns + 1.0, 8.4),
        constrained_layout=True,
    )
    axes = np.asarray(axes).reshape(-1)
    for axis, key in zip(axes, keys):
        combo = combinations[key]
        view = np.asarray(combo["latent_view"], dtype=np.float32)
        color = rank_fraction(np.asarray(combo["errors"], dtype=np.float32))
        points = axis.scatter(view[:, 0], view[:, 1], c=color, cmap="magma", s=7, alpha=0.62)
        axis.set_title(key.replace("::", " × "))
        axis.set_xlabel("latent-manifold PC1")
        axis.set_ylabel("PC2")
    for axis in axes[len(keys) :]:
        axis.axis("off")
    figure.colorbar(points, ax=axes.tolist(), label="error percentile", shrink=0.82, pad=0.02)
    figure.suptitle("Forecast-model internal representation manifolds")
    figure.savefig(output_dir / "figures" / "latent_manifold_maps.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_overlap(
    combinations: Mapping[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    keys = [key for key in combinations if key.startswith("ETTh1::")]
    labels = [key.split("::", 1)[1] for key in keys]
    jaccard = np.eye(len(keys), dtype=np.float32)
    error_correlation = np.eye(len(keys), dtype=np.float32)
    confirmation = np.asarray(combinations[keys[0]]["confirmation_mask"], dtype=bool)
    hard_by_model = np.column_stack(
        [np.asarray(combinations[key]["hard_confirmation"], dtype=bool) for key in keys]
    )
    hard_count = hard_by_model[confirmation].sum(axis=1)
    for left in range(len(keys)):
        for right in range(len(keys)):
            jaccard[left, right] = hard_jaccard(
                np.asarray(combinations[keys[left]]["hard_confirmation"], dtype=bool),
                np.asarray(combinations[keys[right]]["hard_confirmation"], dtype=bool),
            )
            error_correlation[left, right] = float(
                spearmanr(combinations[keys[left]]["errors"], combinations[keys[right]]["errors"]).statistic
            )
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    for axis, values, title in (
        (axes[0], jaccard, "Hard-sample Jaccard"),
        (axes[1], error_correlation, "Error-rank Spearman"),
    ):
        image = axis.imshow(values, cmap="Blues", vmin=0.0, vmax=1.0)
        axis.set_xticks(np.arange(len(labels)), labels, rotation=25)
        axis.set_yticks(np.arange(len(labels)), labels)
        axis.set_title(title)
        for row in range(len(labels)):
            for column in range(len(labels)):
                axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center")
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(output_dir / "figures" / "etth1_cross_model_overlap.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "models": labels,
        "hard_jaccard": jaccard,
        "error_rank_spearman": error_correlation,
        "confirmation_pattern_fraction": {
            "hard_for_none": float(np.mean(hard_count == 0)),
            "hard_for_exactly_one_model": float(np.mean(hard_count == 1)),
            "hard_for_exactly_two_models": float(np.mean(hard_count == 2)),
            "hard_for_all_models": float(np.mean(hard_count == len(keys))),
        },
    }


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"].get("torch_num_threads", 4)))
    output_dir = _project_path(config["output"]["root"]) / config["experiment"]["id"] / config_hash
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)

    combinations_by_dataset: Dict[str, list[str]] = {}
    for item in config["combinations"]:
        dataset_name = str(item["dataset"])
        model_name = str(item["model"])
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model in config: {model_name}")
        combinations_by_dataset.setdefault(dataset_name, []).append(model_name)

    public_combinations: Dict[str, Any] = {}
    array_combinations: Dict[str, Any] = {}
    seeds = [int(value) for value in config["experiment"]["seeds"]]
    analysis = config["analysis"]

    for dataset_name, model_names in combinations_by_dataset.items():
        print(f"\nLoading {dataset_name}", flush=True)
        args = _data_args(config["datasets"][dataset_name], config)
        train_data, _ = data_provider(args, flag="train")
        validation_data, _ = data_provider(args, flag="val")
        train_x, train_y, _ = collect_windows(train_data)
        validation_x, validation_y, _ = collect_windows(validation_data)
        scale_floor = scale_floor_from_train(
            train_x, float(analysis.get("scale_floor_quantile", 0.20))
        )
        masks = temporal_masks(
            validation_x.shape[0],
            float(analysis["validation_development_fraction"]),
            int(analysis["temporal_gap_windows"]),
        )
        train_transition = normalized_future_transition(train_x, train_y, scale_floor)
        validation_transition = normalized_future_transition(validation_x, validation_y, scale_floor)
        train_detector, _ = build_tail_detector_features(
            train_x, int(config["window"]["pred_len"]), int(analysis["seasonal_lag"])
        )
        validation_detector, _ = build_tail_detector_features(
            validation_x, int(config["window"]["pred_len"]), int(analysis["seasonal_lag"])
        )
        data_manifold, data_view, data_manifold_meta = fit_manifold_properties(
            train_detector,
            validation_detector,
            train_transition,
            validation_transition,
            int(analysis["manifold_dimensions"]),
            int(analysis["manifold_neighbors"]),
            int(analysis["manifold_train_reference_sample"]),
            int(config["experiment"]["seed"]),
        )
        data_properties = universal_data_properties(
            validation_x,
            int(config["window"]["pred_len"]),
            scale_floor,
            int(analysis["seasonal_lag"]),
        )

        for model_name in model_names:
            key = f"{dataset_name}::{model_name}"
            print(f"\nAnalyzing {key}", flush=True)
            artifacts = [
                train_or_load_seed(
                    dataset_name,
                    model_name,
                    seed,
                    train_x,
                    train_y,
                    validation_x,
                    config,
                    output_dir,
                    cli.force,
                )
                for seed in seeds
            ]
            predictions = np.stack([item["validation_prediction"] for item in artifacts], axis=0)
            seed_errors = np.stack(
                [
                    sample_standardized_mae(prediction, validation_y)
                    for prediction in predictions
                ],
                axis=0,
            )
            errors = seed_errors.mean(axis=0)
            hard_masks = {
                segment: top_percent_mask(errors, mask, float(analysis["hard_percent"]))
                for segment, mask in masks.items()
            }
            seed_hard_masks = {
                segment: np.stack(
                    [
                        top_percent_mask(seed_error, mask, float(analysis["hard_percent"]))
                        for seed_error in seed_errors
                    ],
                    axis=0,
                )
                for segment, mask in masks.items()
            }
            behavior = model_behavior_properties(validation_x, predictions, scale_floor)

            latent_rows = []
            latent_meta_rows = []
            latent_view = None
            for position, artifact in enumerate(artifacts):
                latent_properties, current_view, latent_meta = fit_manifold_properties(
                    artifact["train_representation"],
                    artifact["validation_representation"],
                    train_transition,
                    validation_transition,
                    int(analysis["manifold_dimensions"]),
                    int(analysis["manifold_neighbors"]),
                    int(analysis["manifold_train_reference_sample"]),
                    seeds[position],
                )
                latent_rows.append(latent_properties)
                latent_meta_rows.append(latent_meta)
                if seeds[position] == int(config["experiment"]["seed"]):
                    latent_view = current_view
            if latent_view is None:
                latent_view = current_view
            latent_manifold = {
                name: np.mean(np.stack([row[name] for row in latent_rows], axis=0), axis=0).astype(np.float32)
                for name in latent_rows[0]
            }

            properties: Dict[str, np.ndarray] = {}
            properties.update({f"data.{name}": value for name, value in data_properties.items()})
            properties.update({f"behavior.{name}": value for name, value in behavior.items()})
            for name, value in data_manifold.items():
                prefix = "oracle" if name == "oracle_transition_novelty" else "data_manifold"
                label = "data_transition_novelty" if name == "oracle_transition_novelty" else name
                properties[f"{prefix}.{label}"] = value
            for name, value in latent_manifold.items():
                prefix = "oracle" if name == "oracle_transition_novelty" else "latent_manifold"
                label = "latent_transition_novelty" if name == "oracle_transition_novelty" else name
                properties[f"{prefix}.{label}"] = value

            basic_data_control_names = [
                "data.within_window_scale",
                "data.level_magnitude",
                "data.trend_strength",
                "data.endpoint_displacement",
            ]
            basic_data_controls = {
                name: properties[name] for name in basic_data_control_names
            }
            statistics = property_statistics(
                properties,
                errors,
                hard_masks,
                masks,
                conditional_controls=basic_data_controls,
            )
            block_names = {
                "data_properties": [name for name in properties if name.startswith("data.")],
                "model_behavior": [name for name in properties if name.startswith("behavior.")],
                "data_manifold": [name for name in properties if name.startswith("data_manifold.")],
                "latent_manifold": [name for name in properties if name.startswith("latent_manifold.")],
            }
            block_names["all_label_free"] = sum(block_names.values(), [])
            block_names["data_plus_latent_manifold"] = (
                block_names["data_properties"] + block_names["latent_manifold"]
            )
            block_names["data_plus_model_behavior"] = (
                block_names["data_properties"] + block_names["model_behavior"]
            )
            probes = {
                block: probe_block(
                    _matrix(properties, names),
                    hard_masks,
                    masks,
                    float(analysis["hard_percent"]),
                )
                for block, names in block_names.items()
            }
            ranked_properties = sorted(
                statistics,
                key=lambda name: statistics[name]["stable_score"],
                reverse=True,
            )
            pairwise_seed_jaccard = {}
            for segment in masks:
                values = []
                for left in range(len(seeds)):
                    for right in range(left + 1, len(seeds)):
                        values.append(
                            hard_jaccard(
                                seed_hard_masks[segment][left], seed_hard_masks[segment][right]
                            )
                        )
                pairwise_seed_jaccard[segment] = float(np.mean(values))
            public_combinations[key] = {
                "dataset": dataset_name,
                "model": model_name,
                "train_windows": int(train_x.shape[0]),
                "validation_windows": int(validation_x.shape[0]),
                "channels": int(train_x.shape[2]),
                "mean_sample_mae": {
                    segment: float(np.mean(errors[mask])) for segment, mask in masks.items()
                },
                "hard_definition": f"top {analysis['hard_percent']}% ensemble sample MAE in standardized dataset space within each temporal block",
                "conditional_analysis_controls": basic_data_control_names,
                "hard_seed_pairwise_jaccard": pairwise_seed_jaccard,
                "ensemble_hard_seed_agreement": {
                    segment: float(
                        np.mean(seed_hard_masks[segment][:, hard_masks[segment]].mean(axis=0))
                    )
                    for segment in masks
                },
                "property_statistics": statistics,
                "top_temporally_stable_properties": [
                    {
                        "property": name,
                        "stable_score": statistics[name]["stable_score"],
                        "development_spearman": statistics[name]["development"]["spearman_error"],
                        "confirmation_spearman": statistics[name]["confirmation"]["spearman_error"],
                        "confirmation_hard_shift": statistics[name]["confirmation"]["hard_standardized_shift"],
                    }
                    for name in ranked_properties[: int(analysis["top_properties"])]
                ],
                "probes": probes,
                "data_manifold_metadata": data_manifold_meta,
                "latent_manifold_metadata_by_seed": {
                    str(seed): meta for seed, meta in zip(seeds, latent_meta_rows)
                },
                "test_accessed": False,
            }
            array_combinations[key] = {
                **public_combinations[key],
                "errors": errors,
                "hard_confirmation": hard_masks["confirmation"],
                "hard_development": hard_masks["development"],
                "development_mask": masks["development"],
                "confirmation_mask": masks["confirmation"],
                "data_view": data_view,
                "latent_view": latent_view,
            }
            del artifacts, predictions, seed_errors, latent_rows
            gc.collect()

        del train_x, train_y, validation_x, validation_y, train_detector, validation_detector
        del train_transition, validation_transition
        gc.collect()

    essence = aggregate_essence(public_combinations)
    conditional_controls = set(
        next(iter(public_combinations.values()))["conditional_analysis_controls"]
    )
    conditional_essence = aggregate_essence(
        public_combinations,
        statistic="basic_data_controlled_spearman_error",
        excluded=conditional_controls,
    )
    cross_model = plot_overlap(array_combinations, output_dir)
    plot_property_heatmap(
        public_combinations,
        essence,
        output_dir,
        int(config["analysis"]["top_properties"]),
    )
    plot_property_heatmap(
        public_combinations,
        conditional_essence,
        output_dir,
        int(config["analysis"]["top_properties"]),
        statistic="basic_data_controlled_spearman_error",
        filename="conditional_property_correlation_heatmap.png",
        title="Difficulty correlation after controlling basic data magnitude and shape",
    )
    plot_probe_heatmap(public_combinations, output_dir)
    plot_etth1_data_maps(array_combinations, output_dir)
    plot_latent_maps(array_combinations, output_dir)

    cross_dataset_tsmixer = {}
    tsmixer_keys = [key for key in public_combinations if key.endswith("::TSMixer")]
    if len(tsmixer_keys) >= 2:
        shared = sorted(
            set.intersection(
                *[set(public_combinations[key]["property_statistics"]) for key in tsmixer_keys]
            )
        )
        cross_dataset_tsmixer = {
            "combinations": tsmixer_keys,
            "property_confirmation_spearman": {
                name: {
                    key: public_combinations[key]["property_statistics"][name]["confirmation"]["spearman_error"]
                    for key in tsmixer_keys
                }
                for name in shared
            },
        }

    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "protocol": {
            "rag_used_in_hard_definition": False,
            "validation_labels_used_in_space": False,
            "validation_labels_used_for_outcome_only": True,
            "oracle_transition_novelty_excluded_from_probes": True,
            "artificial_samples_removed": 0,
            "test_accessed": False,
            "seeds": seeds,
            "difficulty_metric": "sample MAE in standardized dataset space",
            "relative_feature_scale_floor_quantile": float(
                config["analysis"].get("scale_floor_quantile", 0.20)
            ),
            "temporal_embargo_windows": int(config["analysis"]["temporal_gap_windows"]),
        },
        "combinations": public_combinations,
        "cross_model_etth1": cross_model,
        "cross_dataset_tsmixer": cross_dataset_tsmixer,
        "cross_combination_essence": essence,
        "cross_combination_conditional_essence": conditional_essence,
        "decision": {
            "stage": "property discovery only",
            "rag_augmentation_authorized_by_this_study": False,
            "test_accessed": False,
        },
    }
    _write_json(output_dir / "summary.json", summary)
    print(f"\nSummary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
