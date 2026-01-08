"""Sample ranking helpers (best/worst, percentile filtering, etc.)."""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

__all__ = [
    'rank_indices',
    'topk_indices',
    'bucketize_by_percentile',
]


def _to_array(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).ravel()
    if arr.ndim != 1:
        raise ValueError('Values must be 1-D for ranking operations.')
    return arr


def rank_indices(values: Sequence[float], descending: bool = False) -> np.ndarray:
    """Return indices sorted ascending/descending based on the provided scores."""
    arr = _to_array(values)
    order = np.argsort(arr)
    return order[::-1] if descending else order


def topk_indices(values: Sequence[float], k: int, largest: bool = False) -> np.ndarray:
    arr = _to_array(values)
    k = max(1, min(int(k), arr.shape[0]))
    if largest:
        idx = np.argpartition(-arr, k - 1)[:k]
        return idx[np.argsort(-arr[idx])]
    idx = np.argpartition(arr, k - 1)[:k]
    return idx[np.argsort(arr[idx])]


def bucketize_by_percentile(values: Sequence[float], percentiles: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Bucket samples by percentile thresholds, returning (bins, edges)."""
    arr = _to_array(values)
    perc = np.asarray(list(percentiles), dtype=np.float32)
    edges = np.percentile(arr, perc)
    bins = np.digitize(arr, edges, right=True)
    return bins, edges
