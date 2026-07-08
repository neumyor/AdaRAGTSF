"""Utilities for model-specific time-series hardness estimation.

The estimator predicts sample difficulty from local neighborhoods in a
time-series feature space. Reference samples must already have model-specific
losses, normally produced from a trained model's prediction bundle.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from time import perf_counter
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

from tools.difficulty_utils import min_max_normalize


@dataclass
class TSHardnessConfig:
    """Configuration for TS-Hardness feature extraction and scoring."""

    topk: int = 32
    raw_points: int = 32
    acf_lags: int = 24
    freq_bins: int = 24
    trend_points: int = 16
    bandwidth: float | None = None
    weights_raw: float = 0.30
    weights_acf: float = 0.20
    weights_freq: float = 0.20
    weights_trend: float = 0.20
    weights_stats: float = 0.10
    weight_risk: float = 0.70
    weight_novelty: float = 0.20
    weight_inv_neff: float = 0.10
    query_chunk_size: int = 512
    eps: float = 1.0e-8

    def feature_weights(self) -> Dict[str, float]:
        return {
            "raw": float(self.weights_raw),
            "acf": float(self.weights_acf),
            "freq": float(self.weights_freq),
            "trend": float(self.weights_trend),
            "stats": float(self.weights_stats),
        }


@dataclass
class TSHardnessResult:
    """Scoring output for a query set."""

    score: np.ndarray
    local_risk: np.ndarray
    novelty: np.ndarray
    n_eff: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray
    timings: Dict[str, float]
    config: Dict[str, float | int | None]


def _as_3d_windows(windows: np.ndarray) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected windows shaped (samples, time, channels), got {arr.shape}")
    return arr


def _safe_zscore_per_window(windows: np.ndarray, eps: float) -> np.ndarray:
    mu = windows.mean(axis=1, keepdims=True)
    sd = windows.std(axis=1, keepdims=True)
    return (windows - mu) / np.clip(sd, eps, None)


def _take_even_steps(x: np.ndarray, n_points: int) -> np.ndarray:
    if n_points <= 0 or x.shape[1] <= n_points:
        return x
    idx = np.linspace(0, x.shape[1] - 1, num=n_points).round().astype(np.int64)
    return x[:, idx, :]


def _flatten_feature(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(x.shape[0], -1)


def _acf_features(windows: np.ndarray, max_lags: int, eps: float) -> np.ndarray:
    n, t, c = windows.shape
    lags = max(1, min(int(max_lags), t - 1))
    z = _safe_zscore_per_window(windows, eps)
    feats = np.empty((n, lags, c), dtype=np.float32)
    for lag in range(1, lags + 1):
        feats[:, lag - 1, :] = np.mean(z[:, :-lag, :] * z[:, lag:, :], axis=1)
    return _flatten_feature(feats)


def _freq_features(windows: np.ndarray, bins: int, eps: float) -> np.ndarray:
    z = _safe_zscore_per_window(windows, eps)
    spec = np.abs(np.fft.rfft(z, axis=1)).astype(np.float32)
    # Drop the DC component; z-scoring already removes most of it.
    spec = spec[:, 1:, :]
    if spec.shape[1] == 0:
        return np.zeros((windows.shape[0], windows.shape[2]), dtype=np.float32)
    spec = spec[:, : max(1, min(int(bins), spec.shape[1])), :]
    denom = np.sum(spec, axis=1, keepdims=True)
    spec = spec / np.clip(denom, eps, None)
    return _flatten_feature(spec)


def _trend_features(windows: np.ndarray, n_points: int, eps: float) -> np.ndarray:
    # A centered moving average captures low-frequency trend without depending
    # on statsmodels seasonal settings for each dataset frequency.
    t = windows.shape[1]
    kernel_size = max(3, min(t, t // 8 if t >= 24 else 3))
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    padded = np.pad(windows, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    cumsum = np.cumsum(padded, axis=1, dtype=np.float64)
    smooth = (cumsum[:, kernel_size:, :] - cumsum[:, :-kernel_size, :]) / float(kernel_size)
    smooth = smooth.astype(np.float32, copy=False)
    smooth = _safe_zscore_per_window(smooth, eps)
    return _flatten_feature(_take_even_steps(smooth, n_points))


def _stats_features(windows: np.ndarray, eps: float) -> np.ndarray:
    mean = windows.mean(axis=1)
    std = windows.std(axis=1)
    min_v = windows.min(axis=1)
    max_v = windows.max(axis=1)
    first = windows[:, 0, :]
    last = windows[:, -1, :]
    delta = last - first
    value_range = max_v - min_v
    feats = np.concatenate([mean, std, min_v, max_v, delta, value_range], axis=1)
    return np.asarray(feats, dtype=np.float32)


def extract_ts_features(
    windows: np.ndarray,
    config: TSHardnessConfig | None = None,
) -> Dict[str, np.ndarray]:
    """Extract raw, ACF, frequency, and trend features from time-series windows."""

    cfg = config or TSHardnessConfig()
    x = _as_3d_windows(windows)
    z = _safe_zscore_per_window(x, cfg.eps)
    return {
        "raw": _flatten_feature(_take_even_steps(z, cfg.raw_points)),
        "acf": _acf_features(x, cfg.acf_lags, cfg.eps),
        "freq": _freq_features(x, cfg.freq_bins, cfg.eps),
        "trend": _trend_features(x, cfg.trend_points, cfg.eps),
        "stats": _stats_features(x, cfg.eps),
    }


def _fit_standardizers(features: Mapping[str, np.ndarray], eps: float) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, values in features.items():
        mu = values.mean(axis=0, keepdims=True)
        sd = values.std(axis=0, keepdims=True)
        stats[name] = (mu.astype(np.float32), np.clip(sd, eps, None).astype(np.float32))
    return stats


def _apply_standardizers(
    features: Mapping[str, np.ndarray],
    stats: Mapping[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name, values in features.items():
        mu, sd = stats[name]
        out[name] = ((values - mu) / sd).astype(np.float32, copy=False)
    return out


def _weighted_distance_chunk(
    query_features: Mapping[str, np.ndarray],
    ref_features: Mapping[str, np.ndarray],
    feature_weights: Mapping[str, float],
    start: int,
    end: int,
) -> np.ndarray:
    dist = None
    active = [(k, float(v)) for k, v in feature_weights.items() if float(v) > 0.0]
    if not active:
        raise ValueError("At least one feature weight must be positive.")

    for name, weight in active:
        q = query_features[name][start:end]
        r = ref_features[name]
        q_norm = np.sum(q * q, axis=1, keepdims=True)
        r_norm = np.sum(r * r, axis=1, keepdims=True).T
        d2 = np.maximum(q_norm + r_norm - 2.0 * (q @ r.T), 0.0)
        d = np.sqrt(d2, dtype=np.float32)
        dist = weight * d if dist is None else dist + weight * d
    return np.asarray(dist, dtype=np.float32)


def _topk_from_distances(distances: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray]:
    k = min(max(1, int(topk)), distances.shape[1])
    part = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    part_d = np.take_along_axis(distances, part, axis=1)
    order = np.argsort(part_d, axis=1)
    nn_idx = np.take_along_axis(part, order, axis=1)
    nn_dist = np.take_along_axis(part_d, order, axis=1)
    return nn_idx.astype(np.int64), nn_dist.astype(np.float32)


def _kernel_weights(distances: np.ndarray, bandwidth: float | None, eps: float) -> np.ndarray:
    if bandwidth is None or bandwidth <= 0:
        positive = distances[np.isfinite(distances) & (distances > eps)]
        h = float(np.median(positive)) if positive.size else 1.0
    else:
        h = float(bandwidth)
    h = max(h, eps)
    logits = -0.5 * np.square(distances / h)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.clip(weights.sum(axis=1, keepdims=True), eps, None)
    return weights


def estimate_ts_hardness(
    reference_windows: np.ndarray,
    reference_losses: np.ndarray,
    query_windows: np.ndarray,
    config: TSHardnessConfig | None = None,
) -> TSHardnessResult:
    """Estimate model-specific hardness for query windows.

    Args:
        reference_windows: Windows with known model-specific losses.
        reference_losses: Per-sample losses aligned to `reference_windows`.
        query_windows: Windows whose difficulty should be estimated.
        config: Estimator configuration.

    Returns:
        `TSHardnessResult` containing final score and interpretable components.
    """

    cfg = config or TSHardnessConfig()
    ref_x = _as_3d_windows(reference_windows)
    qry_x = _as_3d_windows(query_windows)
    ref_loss = np.asarray(reference_losses, dtype=np.float32).reshape(-1)
    if ref_x.shape[0] != ref_loss.shape[0]:
        raise ValueError(
            f"reference_windows and reference_losses must align, got {ref_x.shape[0]} vs {ref_loss.shape[0]}"
        )
    if ref_x.shape[1:] != qry_x.shape[1:]:
        raise ValueError(f"Reference/query window shapes differ: {ref_x.shape[1:]} vs {qry_x.shape[1:]}")

    timings: Dict[str, float] = {}
    t0 = perf_counter()
    ref_feat = extract_ts_features(ref_x, cfg)
    qry_feat = extract_ts_features(qry_x, cfg)
    timings["feature_seconds"] = perf_counter() - t0

    t1 = perf_counter()
    stats = _fit_standardizers(ref_feat, cfg.eps)
    ref_feat = _apply_standardizers(ref_feat, stats)
    qry_feat = _apply_standardizers(qry_feat, stats)
    timings["standardize_seconds"] = perf_counter() - t1

    qn = qry_x.shape[0]
    k = min(max(1, int(cfg.topk)), ref_x.shape[0])
    nn_idx = np.empty((qn, k), dtype=np.int64)
    nn_dist = np.empty((qn, k), dtype=np.float32)

    t2 = perf_counter()
    chunk = max(1, int(cfg.query_chunk_size))
    for start in range(0, qn, chunk):
        end = min(qn, start + chunk)
        distances = _weighted_distance_chunk(
            qry_feat,
            ref_feat,
            cfg.feature_weights(),
            start,
            end,
        )
        idx, dist = _topk_from_distances(distances, k)
        nn_idx[start:end] = idx
        nn_dist[start:end] = dist
    timings["neighbor_seconds"] = perf_counter() - t2

    t3 = perf_counter()
    weights = _kernel_weights(nn_dist, cfg.bandwidth, cfg.eps)
    local_risk = np.sum(weights * ref_loss[nn_idx], axis=1).astype(np.float32)
    novelty = nn_dist[:, 0].astype(np.float32, copy=False)
    n_eff = (1.0 / np.clip(np.sum(weights * weights, axis=1), cfg.eps, None)).astype(np.float32)

    local_norm = min_max_normalize(local_risk)
    novelty_norm = min_max_normalize(novelty)
    inv_neff_norm = min_max_normalize(1.0 / np.clip(n_eff, cfg.eps, None))
    score = (
        float(cfg.weight_risk) * local_norm
        + float(cfg.weight_novelty) * novelty_norm
        + float(cfg.weight_inv_neff) * inv_neff_norm
    ).astype(np.float32)
    timings["score_seconds"] = perf_counter() - t3
    timings["total_seconds"] = sum(timings.values())

    return TSHardnessResult(
        score=score,
        local_risk=local_risk,
        novelty=novelty,
        n_eff=n_eff,
        neighbor_indices=nn_idx,
        neighbor_distances=nn_dist,
        timings=timings,
        config=asdict(cfg),
    )


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation without requiring scipy at import time."""

    from scipy.stats import spearmanr

    corr = spearmanr(np.asarray(x), np.asarray(y), nan_policy="omit").correlation
    return float(0.0 if corr is None or not np.isfinite(corr) else corr)


def top_percent_labels(errors: np.ndarray, top_percent: float) -> np.ndarray:
    """Return binary labels for samples in the largest-error top percentage."""

    values = np.asarray(errors, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return np.zeros((0,), dtype=np.int64)
    k = max(1, int(np.ceil(values.size * float(top_percent) / 100.0)))
    order = np.argsort(values)[::-1]
    labels = np.zeros(values.shape[0], dtype=np.int64)
    labels[order[:k]] = 1
    return labels


def precision_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    k = max(1, min(int(k), len(scores)))
    order = np.argsort(np.asarray(scores))[::-1][:k]
    return float(np.mean(np.asarray(labels)[order]))


def recall_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    positives = int(np.sum(labels))
    if positives <= 0:
        return 0.0
    k = max(1, min(int(k), len(scores)))
    order = np.argsort(np.asarray(scores))[::-1][:k]
    return float(np.sum(np.asarray(labels)[order]) / positives)


def evaluate_hardness_scores(
    scores_by_name: Mapping[str, np.ndarray],
    true_errors: np.ndarray,
    top_percents: Iterable[int] = (10, 20, 30),
) -> Dict[str, Dict[str, float]]:
    """Evaluate hardness scores against observed model errors."""

    errors = np.asarray(true_errors, dtype=np.float32).reshape(-1)
    out: Dict[str, Dict[str, float]] = {}
    for name, scores_raw in scores_by_name.items():
        scores = np.asarray(scores_raw, dtype=np.float32).reshape(-1)
        if scores.shape[0] != errors.shape[0]:
            raise ValueError(f"Score '{name}' has {scores.shape[0]} rows, expected {errors.shape[0]}")
        metrics: Dict[str, float] = {
            "spearman": spearman_corr(scores, errors),
        }
        for p in top_percents:
            labels = top_percent_labels(errors, p)
            k = int(labels.sum())
            try:
                auroc = roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else 0.0
            except ValueError:
                auroc = 0.0
            try:
                auprc = average_precision_score(labels, scores) if len(np.unique(labels)) == 2 else 0.0
            except ValueError:
                auprc = 0.0
            metrics[f"top{p}_auroc"] = float(auroc)
            metrics[f"top{p}_auprc"] = float(auprc)
            metrics[f"top{p}_precision_at_k"] = precision_at_k(scores, labels, k)
            metrics[f"top{p}_recall_at_k"] = recall_at_k(scores, labels, k)
            metrics[f"top{p}_ndcg"] = float(ndcg_score(labels.reshape(1, -1), scores.reshape(1, -1)))
        out[name] = metrics
    return out
