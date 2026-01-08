"""Utilities for sweeping gate thresholds across retrieval/gating experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, Mapping, Sequence

import json

__all__ = ['sweep_thresholds']


EvalFn = Callable[[float], Mapping[str, float]]


def sweep_thresholds(
    thresholds: Sequence[float],
    evaluate_fn: EvalFn,
    save_path: Path | str | None = None,
) -> Dict[float, Dict[str, float]]:
    """Run a callable for every threshold and optionally persist the aggregated metrics."""
    results: Dict[float, Dict[str, float]] = {}
    for thr in thresholds:
        metrics = dict(evaluate_fn(float(thr)))
        results[float(thr)] = metrics
    if save_path is not None:
        path = Path(save_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
    return results
