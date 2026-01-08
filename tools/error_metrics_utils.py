"""Common error metric helpers reused across diagnostic scripts."""
from __future__ import annotations

from typing import Iterable, Literal, Sequence, Tuple

import numpy as np

MetricName = Literal['mae', 'mse', 'rmse']
Reduction = Literal['mean', 'median', 'sum', 'none']

__all__ = [
    'compute_sample_errors',
    'compute_sample_channel_errors',
    'reduce_errors',
    'compare_models',
]


def _coerce_arrays(pred: np.ndarray, true: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    if pred.shape != true.shape:
        raise ValueError(f'Prediction and target shapes must match, got {pred.shape} vs {true.shape}.')
    return pred, true


def compute_sample_errors(pred: np.ndarray, true: np.ndarray, metric: MetricName = 'mae', axis: int | None = None) -> np.ndarray:
    """Return per-sample errors for the requested metric."""
    pred, true = _coerce_arrays(pred, true)
    diff = pred - true
    if metric == 'mae':
        err = np.abs(diff)
    elif metric == 'mse':
        err = np.square(diff)
    elif metric == 'rmse':
        err = np.sqrt(np.square(diff))
    else:
        raise ValueError(f'Unsupported metric: {metric}')
    if axis is None:
        axis = tuple(range(1, err.ndim)) or 0
    return err.mean(axis=axis)


def compute_sample_channel_errors(
    pred: np.ndarray,
    true: np.ndarray,
    metric: MetricName = 'mae',
    channel_axis: int = -1,
) -> np.ndarray:
    """Return per-sample, per-channel errors by reducing over other axes."""

    pred, true = _coerce_arrays(pred, true)
    if pred.ndim < 3:
        raise ValueError('channel-level errors require at least 3 dimensions (batch, time, channel).')

    diff = np.moveaxis(pred - true, channel_axis, -1)
    if metric == 'mae':
        err = np.abs(diff)
    elif metric == 'mse':
        err = np.square(diff)
    elif metric == 'rmse':
        err = np.sqrt(np.square(diff))
    else:
        raise ValueError(f'Unsupported metric: {metric}')

    reduce_axes = tuple(range(1, err.ndim - 1))
    channel_errors = err.mean(axis=reduce_axes) if reduce_axes else err
    if channel_errors.ndim != 2:
        raise ValueError('Channel error matrix must be 2-D (samples, channels) after reduction.')
    return channel_errors.astype(np.float32, copy=False)


def reduce_errors(errors: np.ndarray, reduction: Reduction = 'mean') -> float | np.ndarray:
    """Aggregate error vectors into a single scalar statistic."""
    if reduction == 'none':
        return errors
    if reduction == 'mean':
        return float(np.mean(errors))
    if reduction == 'median':
        return float(np.median(errors))
    if reduction == 'sum':
        return float(np.sum(errors))
    raise ValueError(f'Unknown reduction: {reduction}')


def compare_models(primary_errors: Sequence[float], baseline_errors: Sequence[float]) -> np.ndarray:
    """Return delta = baseline - primary for each paired sample."""
    primary = np.asarray(primary_errors, dtype=np.float32)
    baseline = np.asarray(baseline_errors, dtype=np.float32)
    if primary.shape != baseline.shape:
        raise ValueError('Both error arrays must share the same shape for comparison.')
    return baseline - primary
