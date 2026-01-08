"""Shared difficulty score normalization utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Tuple

import numpy as np

__all__ = [
    'min_max_normalize',
    'align_indices_and_scores',
    'load_sample_difficulty',
    'load_channel_difficulty',
    'build_channel_difficulty_lookup',
    'align_records_with_channel_difficulty',
]

Mode = Literal['global', 'per_split']


def min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize an array into [0, 1] using its own min/max.

    Args:
        values: Arbitrary shaped array of scores or errors.

    Returns:
        Float32 array scaled into [0, 1]; degenerate inputs become zeros.
    """

    if values.size == 0:
        return values
    v_min = float(values.min())
    v_max = float(values.max())
    if np.isclose(v_min, v_max):
        return np.zeros_like(values, dtype=np.float32)
    normalized = (values - v_min) / (v_max - v_min)
    clipped = np.clip(normalized, 0.0, 1.0)
    return clipped.astype(np.float32)


def align_indices_and_scores(indices_with_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a packed (idx, score) matrix into separate vectors.

    Args:
        indices_with_scores: Array shaped (N, 2) storing indices (col 0) and
            scores (col 1).

    Returns:
        Tuple of (indices[int64], scores[float32]).
    """

    arr = np.asarray(indices_with_scores)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError('Difficulty array must be shaped (N, 2) for alignment.')
    return arr[:, 0].astype(np.int64), arr[:, 1].astype(np.float32)


def _resolve_path(path_like: Any) -> Path:
    """Resolve any filesystem input into an absolute `Path`.

    Args:
        path_like: String or `Path` pointing to a resource on disk.

    Returns:
        Absolute `Path` with symlinks resolved.
    """

    if isinstance(path_like, Path):
        return path_like.expanduser().resolve()
    return Path(str(path_like)).expanduser().resolve()


def load_sample_difficulty(path_like: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Load sample-level difficulty arrays supporting legacy formats.

    Args:
        path_like: Path to `.npy` array storing either a 1-D score vector or a
            `(N, 2)` matrix of `(idx, score)` pairs.

    Returns:
        Tuple of (indices[int64], scores[float32]).
    """

    path = _resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f'Missing sample difficulty file: {path}')

    data = np.load(path, allow_pickle=False)
    if data.ndim == 2 and data.shape[1] == 2:
        return align_indices_and_scores(data)
    if data.ndim == 1:
        indices = np.arange(data.shape[0], dtype=np.int64)
        scores = data.astype(np.float32, copy=False)
        return indices, scores
    raise ValueError(
        'Sample difficulty must be either a 1-D score vector or a (N, 2) array of (idx, score).'
    )


def load_channel_difficulty(path_like: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Load channel-wise difficulty matrices stored as NPZ bundles.

    Args:
        path_like: Path to an `.npz` containing `indices` and
            `channel_difficulty` entries.

    Returns:
        Tuple of (indices[int64], channel_scores[float32]).
    """

    path = _resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f'Missing channel difficulty file: {path}')

    payload = np.load(path, allow_pickle=False)
    required = {'indices', 'channel_difficulty'}
    if not required.issubset(payload.files):
        missing = ', '.join(sorted(required - set(payload.files)))
        raise KeyError(f'Channel difficulty file is missing entries: {missing or "unknown"}')

    indices = payload['indices'].astype(np.int64, copy=False)
    channel_scores = payload['channel_difficulty'].astype(np.float32, copy=False)
    if indices.ndim != 1:
        raise ValueError('Channel difficulty indices must be 1-D.')
    if channel_scores.ndim != 2:
        raise ValueError('Channel difficulty matrix must be 2-D (samples, channels).')
    if channel_scores.shape[0] != indices.shape[0]:
        raise ValueError('Channel difficulty rows must align with provided indices.')

    return indices, channel_scores


def build_channel_difficulty_lookup(path_like: Any) -> Dict[int, np.ndarray]:
    """Convert a channel difficulty NPZ into a sample-index lookup.

    Args:
        path_like: Path to the channel difficulty `.npz` produced by
            `generate_difficulty.py` or equivalent tools.

    Returns:
        Dict mapping `sample_idx` to its float32 channel score vector.
    """

    indices, channel_scores = load_channel_difficulty(path_like)
    lookup: Dict[int, np.ndarray] = {}
    for row_idx, sample_idx in enumerate(indices.astype(np.int64, copy=False)):
        lookup[int(sample_idx)] = channel_scores[row_idx].astype(np.float32, copy=False)
    if not lookup:
        raise RuntimeError(f'Channel difficulty file {path_like} is empty')
    return lookup


def align_records_with_channel_difficulty(
    records: Iterable[Mapping[str, Any]],
    channel_lookup: Mapping[int, np.ndarray],
    *,
    sample_key: str = 'sample_idx',
    channel_key: str = 'channel_idx',
    error_key: str = 'error',
    score_field: str = 'difficulty',
    require_finite_error: bool = True,
) -> List[Dict[str, Any]]:
    """Attach per-channel difficulty scores to record dictionaries.

    Args:
        records: Iterable of dict-like entries containing sample/channel keys.
        channel_lookup: Mapping from sample index to channel score vector.
        sample_key: Record key that stores the sample index.
        channel_key: Record key that stores the channel index.
        error_key: Record key that stores the numeric error metric.
        score_field: Field name to write the aligned difficulty score into.
        require_finite_error: When True, skip rows whose error is NaN/inf.

    Returns:
        New list of dicts cloned from the input and enriched with `score_field`.
    """

    aligned: List[Dict[str, Any]] = []
    for record in records:
        if sample_key not in record or channel_key not in record:
            continue
        sample_idx = int(record[sample_key])
        channel_idx = int(record[channel_key])
        channel_scores = channel_lookup.get(sample_idx)
        if channel_scores is None or channel_idx < 0 or channel_idx >= channel_scores.shape[0]:
            continue
        score = float(channel_scores[channel_idx])
        if not np.isfinite(score):
            continue
        if require_finite_error:
            error_value = record.get(error_key)
            if error_value is None or not np.isfinite(float(error_value)):
                continue
        enriched = dict(record)
        enriched[score_field] = score
        aligned.append(enriched)
    return aligned
