"""Reusable primitives for retrieval-constrained time-series synthesis.

The helpers in this module deliberately operate on whole multivariate windows.
All temporal filtering uses absolute raw-series offsets and all location/scale
alignment parameters are estimated from histories, never from future labels.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from tools.ts_hardness_utils import TSHardnessConfig, extract_ts_features


_EPS = 1.0e-6


def build_tail_detector_features(
    histories: np.ndarray,
    pred_len: int,
    seasonal_lag: int = 24,
    eps: float = _EPS,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Build compact, history-only features for model-hardness prediction.

    The feature set deliberately combines level/scale statistics, recent
    regime shifts, autocorrelation, trend, and disagreement between three
    label-free forecasts (last value, seasonal repeat, and linear trend).
    It never reads a future target.
    """

    x = np.asarray(histories, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] < 4:
        raise ValueError(f"Expected histories shaped (samples, time>=4, channels), got {x.shape}")
    if int(pred_len) <= 0 or int(seasonal_lag) <= 0:
        raise ValueError("pred_len and seasonal_lag must be positive")

    _, steps, channels = x.shape
    lag = min(int(seasonal_lag), steps - 1)
    recent_steps = min(max(2, lag), steps // 2)
    recent = x[:, -recent_steps:, :]
    previous = x[:, -2 * recent_steps : -recent_steps, :]
    differences = np.diff(x, axis=1)
    recent_differences = np.diff(recent, axis=1)

    mean = x.mean(axis=1)
    std = np.clip(x.std(axis=1), eps, None)
    value_range = x.max(axis=1) - x.min(axis=1)
    first = x[:, 0, :]
    last = x[:, -1, :]
    delta = last - first
    recent_mean = recent.mean(axis=1)
    recent_std = recent.std(axis=1)
    previous_mean = previous.mean(axis=1)
    previous_std = previous.std(axis=1)
    diff_mean = differences.mean(axis=1)
    diff_std = differences.std(axis=1)
    recent_diff_mean = recent_differences.mean(axis=1)
    recent_diff_std = recent_differences.std(axis=1)

    time = np.arange(steps, dtype=np.float32)
    centered_time = time - time.mean()
    slope = np.sum((x - mean[:, None, :]) * centered_time[None, :, None], axis=1)
    slope /= float(np.sum(centered_time * centered_time))

    def lag_correlation(values: np.ndarray, offset: int) -> np.ndarray:
        left = values[:, :-offset, :]
        right = values[:, offset:, :]
        left_centered = left - left.mean(axis=1, keepdims=True)
        right_centered = right - right.mean(axis=1, keepdims=True)
        numerator = np.mean(left_centered * right_centered, axis=1)
        denominator = np.clip(left.std(axis=1) * right.std(axis=1), eps, None)
        return numerator / denominator

    acf1 = lag_correlation(x, 1)
    acf_seasonal = lag_correlation(x, lag)
    seasonal_gap = last - x[:, -lag - 1, :]

    horizon = np.arange(1, int(pred_len) + 1, dtype=np.float32)[None, :, None]
    last_forecast = np.repeat(last[:, None, :], int(pred_len), axis=1)
    seasonal_pattern = x[:, -lag:, :]
    seasonal_rows = np.arange(int(pred_len)) % lag
    seasonal_forecast = seasonal_pattern[:, seasonal_rows, :]
    trend_forecast = last[:, None, :] + slope[:, None, :] * horizon
    proxy_forecasts = np.stack([last_forecast, seasonal_forecast, trend_forecast], axis=1)
    forecast_disagreement = proxy_forecasts.std(axis=1).mean(axis=1) / std

    blocks = {
        "mean": mean,
        "std": std,
        "range_over_std": value_range / std,
        "last": last,
        "delta_over_std": delta / std,
        "slope_horizon_over_std": slope * float(pred_len) / std,
        "diff_mean_over_std": diff_mean / std,
        "diff_std_over_std": diff_std / std,
        "recent_mean_shift_over_std": (recent_mean - previous_mean) / std,
        "recent_std_ratio": recent_std / np.clip(previous_std, eps, None),
        "recent_diff_mean_over_std": recent_diff_mean / std,
        "recent_diff_std_over_std": recent_diff_std / std,
        "acf1": acf1,
        "acf_seasonal": acf_seasonal,
        "seasonal_gap_over_std": seasonal_gap / std,
        "proxy_forecast_disagreement": forecast_disagreement,
    }
    features = np.concatenate(list(blocks.values()), axis=1).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    names = tuple(f"{name}.ch{channel}" for name in blocks for channel in range(channels))
    if features.shape[1] != len(names):
        raise RuntimeError("Tail detector feature names and columns do not align")
    return features, names


def collect_windows(dataset: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return histories, future labels, and absolute starts for a dataset split."""

    required = ("data_x", "data_y", "seq_len", "pred_len", "window_start_offset")
    missing = [name for name in required if not hasattr(dataset, name)]
    if missing:
        raise AttributeError(f"Dataset is missing synthesis metadata: {missing}")

    data_x = np.asarray(dataset.data_x, dtype=np.float32)
    data_y = np.asarray(dataset.data_y, dtype=np.float32)
    seq_len = int(dataset.seq_len)
    pred_len = int(dataset.pred_len)
    count = len(dataset)

    history_view = np.lib.stride_tricks.sliding_window_view(data_x, seq_len, axis=0)
    future_view = np.lib.stride_tricks.sliding_window_view(data_y[seq_len:], pred_len, axis=0)
    histories = np.transpose(history_view[:count], (0, 2, 1)).copy()
    futures = np.transpose(future_view[:count], (0, 2, 1)).copy()
    starts = int(dataset.window_start_offset) + np.arange(count, dtype=np.int64)

    expected_history = (count, seq_len, data_x.shape[1])
    expected_future = (count, pred_len, data_y.shape[1])
    if histories.shape != expected_history or futures.shape != expected_future:
        raise RuntimeError(
            "Window extraction shape mismatch: "
            f"history={histories.shape}/{expected_history}, future={futures.shape}/{expected_future}"
        )
    return histories, futures, starts


def build_joint_history_embedding(
    reference_histories: np.ndarray,
    query_histories: np.ndarray,
    config: TSHardnessConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build one global multichannel embedding per history window.

    Each feature family is standardized from the reference train corpus,
    normalized by its dimensionality, and weighted before concatenation. Thus
    high-dimensional blocks do not dominate only because they contain more
    coordinates.
    """

    cfg = config or TSHardnessConfig()
    ref = np.asarray(reference_histories, dtype=np.float32)
    qry = np.asarray(query_histories, dtype=np.float32)
    if ref.ndim != 3 or qry.ndim != 3 or ref.shape[1:] != qry.shape[1:]:
        raise ValueError(f"Reference/query histories must align, got {ref.shape} and {qry.shape}")

    ref_blocks = extract_ts_features(ref, cfg)
    qry_blocks = extract_ts_features(qry, cfg)
    ref_out = []
    qry_out = []
    block_meta: Dict[str, Any] = {}
    for name, weight in cfg.feature_weights().items():
        if float(weight) <= 0.0:
            continue
        ref_values = np.asarray(ref_blocks[name], dtype=np.float32)
        qry_values = np.asarray(qry_blocks[name], dtype=np.float32)
        mean = ref_values.mean(axis=0, keepdims=True)
        scale = np.clip(ref_values.std(axis=0, keepdims=True), cfg.eps, None)
        dimensional_scale = np.sqrt(max(1, ref_values.shape[1]))
        weight_scale = np.sqrt(float(weight)) / dimensional_scale
        ref_out.append(((ref_values - mean) / scale * weight_scale).astype(np.float32))
        qry_out.append(((qry_values - mean) / scale * weight_scale).astype(np.float32))
        block_meta[name] = {"dimensions": int(ref_values.shape[1]), "weight": float(weight)}

    if not ref_out:
        raise ValueError("At least one joint-history feature block must be enabled")
    metadata = {
        "embedding": "standardized_weighted_joint_ts_features",
        "feature_config": asdict(cfg),
        "blocks": block_meta,
        "dimensions": int(sum(block.shape[1] for block in ref_out)),
    }
    return np.concatenate(ref_out, axis=1), np.concatenate(qry_out, axis=1), metadata


def causal_topk_neighbors(
    corpus_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    corpus_starts: np.ndarray,
    query_starts: np.ndarray,
    window_span: int,
    topk: int,
    query_chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return strict-causal top-k indices and Euclidean distances.

    A corpus window is eligible only when its complete history and label future
    finish no later than the query history begins.
    """

    corpus = np.asarray(corpus_embeddings, dtype=np.float32)
    query = np.asarray(query_embeddings, dtype=np.float32)
    corpus_ts = np.asarray(corpus_starts, dtype=np.int64).reshape(-1)
    query_ts = np.asarray(query_starts, dtype=np.int64).reshape(-1)
    if corpus.ndim != 2 or query.ndim != 2 or corpus.shape[1] != query.shape[1]:
        raise ValueError(f"Corpus/query embeddings must be aligned matrices, got {corpus.shape}/{query.shape}")
    if corpus.shape[0] != corpus_ts.size or query.shape[0] != query_ts.size:
        raise ValueError("Embedding rows and timestamp rows must align")
    if window_span <= 0 or topk <= 0:
        raise ValueError("window_span and topk must be positive")

    k = min(int(topk), corpus.shape[0])
    indices = np.full((query.shape[0], k), -1, dtype=np.int64)
    distances = np.full((query.shape[0], k), np.inf, dtype=np.float32)
    corpus_norm = np.sum(corpus * corpus, axis=1, dtype=np.float32)
    chunk = max(1, int(query_chunk_size))

    for start in range(0, query.shape[0], chunk):
        end = min(query.shape[0], start + chunk)
        q = query[start:end]
        d2 = np.maximum(
            np.sum(q * q, axis=1, keepdims=True, dtype=np.float32)
            + corpus_norm[None, :]
            - 2.0 * (q @ corpus.T),
            0.0,
        )
        eligible = corpus_ts[None, :] + int(window_span) <= query_ts[start:end, None]
        d2[~eligible] = np.inf
        take = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        take_d2 = np.take_along_axis(d2, take, axis=1)
        order = np.argsort(take_d2, axis=1)
        take = np.take_along_axis(take, order, axis=1)
        take_d2 = np.take_along_axis(take_d2, order, axis=1)
        valid = np.isfinite(take_d2)
        indices[start:end] = np.where(valid, take, -1)
        distances[start:end] = np.where(valid, np.sqrt(take_d2), np.inf)

    return indices, distances


def random_causal_neighbors(
    corpus_starts: np.ndarray,
    query_starts: np.ndarray,
    window_span: int,
    topk: int,
    seed: int,
) -> np.ndarray:
    """Draw deterministic random neighbors from the same causal candidate pool."""

    corpus_ts = np.asarray(corpus_starts, dtype=np.int64).reshape(-1)
    query_ts = np.asarray(query_starts, dtype=np.int64).reshape(-1)
    out = np.full((query_ts.size, int(topk)), -1, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    for row, query_start in enumerate(query_ts):
        eligible = np.flatnonzero(corpus_ts + int(window_span) <= query_start)
        if eligible.size == 0:
            continue
        replace = eligible.size < int(topk)
        out[row] = rng.choice(eligible, size=int(topk), replace=replace)
    return out


def align_and_average_neighbor_futures(
    query_histories: np.ndarray,
    corpus_histories: np.ndarray,
    corpus_futures: np.ndarray,
    neighbor_indices: np.ndarray,
    topk: int | None = None,
    eps: float = _EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """History-align neighbor futures and average them for each query.

    Location and scale are estimated only from histories. Invalid neighbor
    indices are ignored. The returned count makes partial early causal pools
    explicit.
    """

    query = np.asarray(query_histories, dtype=np.float32)
    corpus_x = np.asarray(corpus_histories, dtype=np.float32)
    corpus_y = np.asarray(corpus_futures, dtype=np.float32)
    neighbors = np.asarray(neighbor_indices, dtype=np.int64)
    if topk is not None:
        neighbors = neighbors[:, : int(topk)]
    if query.shape[0] != neighbors.shape[0]:
        raise ValueError("Query histories and neighbor rows must align")

    pred_len = corpus_y.shape[1]
    channels = corpus_y.shape[2]
    output = np.full((query.shape[0], pred_len, channels), np.nan, dtype=np.float32)
    counts = np.zeros(query.shape[0], dtype=np.int64)
    query_mean = query.mean(axis=1, keepdims=True)
    query_std = np.clip(query.std(axis=1, keepdims=True), eps, None)

    for row in range(query.shape[0]):
        idx = neighbors[row]
        idx = idx[(idx >= 0) & (idx < corpus_x.shape[0])]
        if idx.size == 0:
            continue
        neighbor_x = corpus_x[idx]
        neighbor_y = corpus_y[idx]
        neighbor_mean = neighbor_x.mean(axis=1, keepdims=True)
        neighbor_std = np.clip(neighbor_x.std(axis=1, keepdims=True), eps, None)
        aligned = (
            (neighbor_y - neighbor_mean) / neighbor_std * query_std[row : row + 1]
            + query_mean[row : row + 1]
        )
        output[row] = aligned.mean(axis=0)
        counts[row] = idx.size
    return output, counts


def synthesize_aligned_neighbor_mix(
    histories: np.ndarray,
    futures: np.ndarray,
    seed_rows: np.ndarray,
    neighbor_rows: np.ndarray,
    alpha: float,
    selection: str = "future_consistent",
    target_mode: str = "mixed_future",
    eps: float = _EPS,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Interpolate seeds toward aligned causal neighbors with small steps.

    ``nearest_history`` uses the first (already distance-sorted) neighbor.
    ``future_consistent`` uses training labels to select, among the retrieved
    candidates, the neighbor whose aligned future is most compatible with the
    seed future. This is supervised *training-only* filtering; callers must not
    use it to select neighbors for validation or test queries.

    Target modes test where label noise enters: ``mixed_future`` interpolates
    both sides, ``seed_future`` treats the small history perturbation as
    label-preserving, and ``level_shifted_seed`` preserves the seed residual
    path while shifting its future by the synthetic history's final offset.
    """

    x = np.asarray(histories, dtype=np.float32)
    y = np.asarray(futures, dtype=np.float32)
    seeds = np.asarray(seed_rows, dtype=np.int64).reshape(-1)
    neighbors = np.asarray(neighbor_rows, dtype=np.int64)
    if x.ndim != 3 or y.ndim != 3 or x.shape[0] != y.shape[0] or x.shape[2] != y.shape[2]:
        raise ValueError(f"Histories/futures must be aligned 3D arrays, got {x.shape}/{y.shape}")
    if neighbors.ndim != 2 or neighbors.shape[0] != x.shape[0]:
        raise ValueError("neighbor_rows must have one row per real training sample")
    if np.any((seeds < 0) | (seeds >= x.shape[0])):
        raise ValueError("seed_rows contains an out-of-range index")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if selection not in {"nearest_history", "future_consistent"}:
        raise ValueError(f"Unknown neighbor selection: {selection}")
    if target_mode not in {"mixed_future", "seed_future", "level_shifted_seed"}:
        raise ValueError(f"Unknown target mode: {target_mode}")

    synthetic_x = np.empty((seeds.size, *x.shape[1:]), dtype=np.float32)
    synthetic_y = np.empty((seeds.size, *y.shape[1:]), dtype=np.float32)
    chosen_rows = np.empty(seeds.size, dtype=np.int64)
    future_consistency = np.empty(seeds.size, dtype=np.float32)
    history_rms = np.empty(seeds.size, dtype=np.float32)

    for position, seed_row in enumerate(seeds):
        candidates = neighbors[int(seed_row)]
        candidates = candidates[(candidates >= 0) & (candidates < x.shape[0])]
        if candidates.size == 0:
            raise RuntimeError(f"Seed {seed_row} has no valid neighbor")

        seed_x = x[int(seed_row)]
        seed_y = y[int(seed_row)]
        seed_mean = seed_x.mean(axis=0, keepdims=True)
        seed_std = np.clip(seed_x.std(axis=0, keepdims=True), eps, None)
        candidate_x = x[candidates]
        candidate_y = y[candidates]
        candidate_mean = candidate_x.mean(axis=1, keepdims=True)
        candidate_std = np.clip(candidate_x.std(axis=1, keepdims=True), eps, None)
        aligned_x = (candidate_x - candidate_mean) / candidate_std * seed_std[None, :, :] + seed_mean[None, :, :]
        aligned_y = (candidate_y - candidate_mean) / candidate_std * seed_std[None, :, :] + seed_mean[None, :, :]
        consistency = np.mean(np.abs((aligned_y - seed_y[None, :, :]) / seed_std[None, :, :]), axis=(1, 2))

        chosen_position = 0 if selection == "nearest_history" else int(np.argmin(consistency))
        chosen_x = aligned_x[chosen_position]
        chosen_y = aligned_y[chosen_position]
        synthetic_x[position] = seed_x + float(alpha) * (chosen_x - seed_x)
        if target_mode == "mixed_future":
            synthetic_y[position] = seed_y + float(alpha) * (chosen_y - seed_y)
        elif target_mode == "seed_future":
            synthetic_y[position] = seed_y
        else:
            final_level_shift = synthetic_x[position, -1, :] - seed_x[-1, :]
            synthetic_y[position] = seed_y + final_level_shift[None, :]
        chosen_rows[position] = int(candidates[chosen_position])
        future_consistency[position] = float(consistency[chosen_position])
        history_rms[position] = float(np.sqrt(np.mean((chosen_x - seed_x) ** 2)))

    metadata = {
        "seed_rows": seeds.copy(),
        "chosen_neighbor_rows": chosen_rows,
        "future_consistency": future_consistency,
        "aligned_history_rms": history_rms,
        "alpha": np.full(seeds.size, float(alpha), dtype=np.float32),
    }
    return synthetic_x, synthetic_y, metadata


def synthesize_retrieved_transition_graft(
    histories: np.ndarray,
    futures: np.ndarray,
    seed_rows: np.ndarray,
    neighbor_rows: np.ndarray,
    splice_fraction: float = 0.5,
    blend_steps: int = 12,
    selection: str = "future_diverse",
    scale_ratio_min: float = 0.5,
    scale_ratio_max: float = 2.0,
    history_scale_floor_quantile: float = 0.0,
    eps: float = _EPS,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Graft a retrieved real transition onto a seed prefix.

    The seed is kept through a history-only splice point.  A strict-causal
    retrieved donor supplies the remaining history and the complete future.
    Donor increments are anchored at the seed's splice value and rescaled with
    history statistics only.  A short blend inside the observed history makes
    the junction continuous while keeping the synthetic label and the latter
    history segment on one real donor transition.

    ``future_diverse`` deliberately chooses the retrieved candidate whose
    aligned continuation differs most from the seed future.  This is a
    training-only novelty criterion: the future is not used for retrieval or
    alignment, and the resulting label is always the donor's transformed real
    future.  ``future_consistent`` and ``nearest_history`` provide conservative
    controls. ``future_diverse_balanced`` preserves that preference among the
    least-used available donors, preventing a small causal donor pool from
    being replayed across many seeds.
    """

    x = np.asarray(histories, dtype=np.float32)
    y = np.asarray(futures, dtype=np.float32)
    seeds = np.asarray(seed_rows, dtype=np.int64).reshape(-1)
    neighbors = np.asarray(neighbor_rows, dtype=np.int64)
    if x.ndim != 3 or y.ndim != 3 or x.shape[0] != y.shape[0] or x.shape[2] != y.shape[2]:
        raise ValueError(f"Histories/futures must be aligned 3D arrays, got {x.shape}/{y.shape}")
    if neighbors.ndim != 2 or neighbors.shape[0] != x.shape[0]:
        raise ValueError("neighbor_rows must have one row per real training sample")
    if np.any((seeds < 0) | (seeds >= x.shape[0])):
        raise ValueError("seed_rows contains an out-of-range index")
    if not 0.0 < float(splice_fraction) < 1.0:
        raise ValueError("splice_fraction must be strictly between 0 and 1")
    if int(blend_steps) < 1:
        raise ValueError("blend_steps must be positive")
    if selection not in {
        "nearest_history",
        "future_consistent",
        "future_diverse",
        "future_diverse_balanced",
    }:
        raise ValueError(f"Unknown neighbor selection: {selection}")
    if not 0.0 < float(scale_ratio_min) <= float(scale_ratio_max):
        raise ValueError("scale ratio bounds must be positive and ordered")
    if not 0.0 <= float(history_scale_floor_quantile) < 1.0:
        raise ValueError("history_scale_floor_quantile must be in [0, 1)")

    history_steps = x.shape[1]
    splice = int(np.floor(history_steps * float(splice_fraction))) - 1
    splice = min(max(splice, 1), history_steps - 2)
    effective_blend = min(int(blend_steps), history_steps - splice - 1)
    blend_weights = np.linspace(0.0, 1.0, effective_blend + 1, dtype=np.float32)[1:]
    if float(history_scale_floor_quantile) > 0.0:
        window_scales = x.std(axis=1)
        channel_floor = np.quantile(
            window_scales, float(history_scale_floor_quantile), axis=0
        )
        shared_floor = float(
            np.quantile(window_scales, float(history_scale_floor_quantile))
        )
        scale_floor = np.maximum(channel_floor, shared_floor).astype(np.float32)
    else:
        scale_floor = np.zeros(x.shape[2], dtype=np.float32)
    scale_floor = np.clip(scale_floor, eps, None)
    if float(history_scale_floor_quantile) > 0.0:
        corpus_scales = np.maximum(x.std(axis=1), scale_floor[None, :])
        corpus_step_sizes = np.sqrt(
            np.mean((np.diff(x, axis=1) / corpus_scales[:, None, :]) ** 2, axis=(1, 2))
        )
        typical_normalized_step = float(np.median(corpus_step_sizes))
    else:
        typical_normalized_step = float(eps)

    synthetic_x = np.empty((seeds.size, *x.shape[1:]), dtype=np.float32)
    synthetic_y = np.empty((seeds.size, *y.shape[1:]), dtype=np.float32)
    chosen_rows = np.empty(seeds.size, dtype=np.int64)
    transition_distance = np.empty(seeds.size, dtype=np.float32)
    history_distance = np.empty(seeds.size, dtype=np.float32)
    future_distance = np.empty(seeds.size, dtype=np.float32)
    splice_step_ratio = np.empty(seeds.size, dtype=np.float32)
    chosen_scale_ratio = np.empty((seeds.size, x.shape[2]), dtype=np.float32)
    chosen_donor_prior_usage = np.empty(seeds.size, dtype=np.int64)
    donor_usage = np.zeros(x.shape[0], dtype=np.int64)

    for position, seed_row in enumerate(seeds):
        candidates = neighbors[int(seed_row)]
        candidates = candidates[(candidates >= 0) & (candidates < x.shape[0])]
        if candidates.size == 0:
            raise RuntimeError(f"Seed {seed_row} has no valid neighbor")

        seed_x = x[int(seed_row)]
        seed_y = y[int(seed_row)]
        seed_scale = np.maximum(seed_x.std(axis=0), scale_floor)
        candidate_x = x[candidates]
        candidate_y = y[candidates]
        candidate_scale = np.maximum(candidate_x.std(axis=1), scale_floor[None, :])
        ratios = np.clip(
            seed_scale[None, :] / candidate_scale,
            float(scale_ratio_min),
            float(scale_ratio_max),
        ).astype(np.float32)

        candidate_full = np.concatenate([candidate_x, candidate_y], axis=1)
        aligned_full = (
            seed_x[splice][None, None, :]
            + (candidate_full - candidate_x[:, splice : splice + 1, :]) * ratios[:, None, :]
        ).astype(np.float32)
        aligned_future = aligned_full[:, history_steps:, :]
        distances = np.mean(
            np.abs((aligned_future - seed_y[None, :, :]) / seed_scale[None, None, :]),
            axis=(1, 2),
        )
        if selection == "nearest_history":
            chosen_position = 0
        elif selection == "future_consistent":
            chosen_position = int(np.argmin(distances))
        elif selection == "future_diverse":
            chosen_position = int(np.argmax(distances))
        else:
            usage = donor_usage[candidates]
            least_used = np.flatnonzero(usage == np.min(usage))
            chosen_position = int(least_used[np.argmax(distances[least_used])])

        chosen_full = aligned_full[chosen_position]
        grafted_x = chosen_full[:history_steps].copy()
        grafted_x[: splice + 1] = seed_x[: splice + 1]
        blend_slice = slice(splice + 1, splice + 1 + effective_blend)
        weights = blend_weights[:, None]
        grafted_x[blend_slice] = (
            (1.0 - weights) * seed_x[blend_slice] + weights * chosen_full[blend_slice]
        )
        grafted_y = chosen_full[history_steps:].copy()

        synthetic_x[position] = grafted_x
        synthetic_y[position] = grafted_y
        chosen_rows[position] = int(candidates[chosen_position])
        chosen_donor_prior_usage[position] = int(donor_usage[chosen_rows[position]])
        donor_usage[chosen_rows[position]] += 1
        transition_distance[position] = float(distances[chosen_position])
        history_distance[position] = float(
            np.sqrt(np.mean(((grafted_x - seed_x) / seed_scale[None, :]) ** 2))
        )
        future_distance[position] = float(
            np.sqrt(np.mean(((grafted_y - seed_y) / seed_scale[None, :]) ** 2))
        )
        seed_step = np.sqrt(np.mean(((seed_x[splice + 1] - seed_x[splice]) / seed_scale) ** 2))
        graft_step = np.sqrt(np.mean(((grafted_x[splice + 1] - grafted_x[splice]) / seed_scale) ** 2))
        splice_step_ratio[position] = float(
            graft_step / max(seed_step, typical_normalized_step, eps)
        )
        chosen_scale_ratio[position] = ratios[chosen_position]

    if not np.all(np.isfinite(synthetic_x)) or not np.all(np.isfinite(synthetic_y)):
        raise RuntimeError("Transition graft produced non-finite values")
    metadata = {
        "seed_rows": seeds.copy(),
        "chosen_neighbor_rows": chosen_rows,
        "transition_distance_from_seed": transition_distance,
        "normalized_history_rms_from_seed": history_distance,
        "normalized_future_rms_from_seed": future_distance,
        "splice_step_ratio": splice_step_ratio,
        "scale_ratio": chosen_scale_ratio,
        "chosen_donor_prior_usage": chosen_donor_prior_usage,
        "splice_index": np.full(seeds.size, splice, dtype=np.int64),
        "blend_steps": np.full(seeds.size, effective_blend, dtype=np.int64),
        "history_scale_floor": np.repeat(scale_floor[None, :], seeds.size, axis=0),
        "typical_normalized_step": np.full(
            seeds.size, typical_normalized_step, dtype=np.float32
        ),
    }
    return synthetic_x, synthetic_y, metadata


def sample_errors(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-sample MAE/MSE with NaNs for unavailable predictions."""

    pred = np.asarray(predictions, dtype=np.float32)
    true = np.asarray(targets, dtype=np.float32)
    if pred.shape != true.shape:
        raise ValueError(f"Prediction/target shapes differ: {pred.shape}/{true.shape}")
    finite = np.all(np.isfinite(pred), axis=(1, 2))
    mae = np.full(pred.shape[0], np.nan, dtype=np.float32)
    mse = np.full(pred.shape[0], np.nan, dtype=np.float32)
    delta = pred[finite] - true[finite]
    mae[finite] = np.mean(np.abs(delta), axis=(1, 2))
    mse[finite] = np.mean(delta * delta, axis=(1, 2))
    return {"mae": mae, "mse": mse}


def summarize_error_groups(
    method_errors: Mapping[str, Mapping[str, np.ndarray]],
    group_masks: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, Dict[str, float | int]]]:
    """Aggregate per-sample errors for named methods and sample groups."""

    summary: Dict[str, Dict[str, Dict[str, float | int]]] = {}
    for group_name, raw_mask in group_masks.items():
        mask = np.asarray(raw_mask, dtype=bool)
        summary[group_name] = {}
        for method_name, metrics in method_errors.items():
            method_summary: Dict[str, float | int] = {}
            for metric_name in ("mae", "mse"):
                values = np.asarray(metrics[metric_name], dtype=np.float32)
                selected = values[mask & np.isfinite(values)]
                method_summary[metric_name] = float(np.mean(selected)) if selected.size else float("nan")
                method_summary["num_samples"] = int(selected.size)
            summary[group_name][method_name] = method_summary
    return summary
