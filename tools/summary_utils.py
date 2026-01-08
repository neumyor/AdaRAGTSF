"""File output helpers for CSV/JSON summaries shared across scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    'write_json',
    'write_table',
    'ensure_dir',
    'parse_long_term_experiment_name',
    'load_test_metrics',
    'collect_test_metric_rows',
    'summarize_test_metrics',
]


def ensure_dir(path_like: Path | str) -> Path:
    path = Path(path_like).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(data: Mapping[str, object], save_path: Path | str, indent: int = 2) -> Path:
    path = Path(save_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False))
    return path


def write_table(rows: Sequence[Mapping[str, object]] | pd.DataFrame, save_path: Path | str) -> Path:
    path = Path(save_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False)
    else:
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
    return path


def parse_long_term_experiment_name(name: str) -> dict[str, object]:
    """Parse a long-term forecasting folder name into metadata fields."""
    prefix = 'long_term_forecast_'
    info: dict[str, object] = {'experiment_name': name}
    if not name.startswith(prefix):
        return info

    tokens = name[len(prefix):].split('_')
    if tokens:
        info['timestamp'] = tokens[0]
    if len(tokens) > 1:
        info['model'] = tokens[1]

    dataset_tokens: list[str] = []
    idx = 2
    while idx < len(tokens) and not tokens[idx].isdigit():
        dataset_tokens.append(tokens[idx])
        idx += 1
    if dataset_tokens:
        info['dataset'] = '_'.join(dataset_tokens)

    if idx < len(tokens) and tokens[idx].isdigit():
        info['seq_len'] = int(tokens[idx])
        idx += 1
    if idx < len(tokens) and tokens[idx].isdigit():
        info['pred_len'] = int(tokens[idx])
        idx += 1

    if idx < len(tokens):
        info['setting'] = '_'.join(tokens[idx:])
    return info


def load_test_metrics(experiment_dir: Path | str, metrics_relpath: str = 'results/test_metrics.npy') -> dict[str, float]:
    """Load test MAE/MSE metrics saved by training scripts."""
    exp_dir = Path(experiment_dir)
    metrics_path = exp_dir / metrics_relpath
    metrics = np.load(metrics_path)
    if metrics.shape[0] < 2:
        raise ValueError(f'Expected at least two metrics in {metrics_path}')
    return {'test_mae': float(metrics[0]), 'test_mse': float(metrics[1])}


def collect_test_metric_rows(
    log_root: Path | str,
    *,
    metrics_relpath: str = 'results/test_metrics.npy',
    strict: bool = False,
) -> list[dict[str, object]]:
    """Collect metadata + metrics rows for every experiment folder under ``log_root``."""

    root = Path(log_root)
    if not root.exists():
        raise FileNotFoundError(f'Log directory not found: {root}')

    rows: list[dict[str, object]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        metrics_path = child / metrics_relpath
        if not metrics_path.exists():
            if strict:
                raise FileNotFoundError(f'Missing metrics file: {metrics_path}')
            continue
        row = parse_long_term_experiment_name(child.name)
        row.update(load_test_metrics(child, metrics_relpath=metrics_relpath))
        rows.append(row)
    return rows


def summarize_test_metrics(
    log_root: Path | str,
    *,
    metrics_relpath: str = 'results/test_metrics.npy',
    sort_by: Sequence[str] | None = ('model', 'dataset', 'setting'),
) -> pd.DataFrame:
    """Return a DataFrame summary of experiment settings and their test metrics."""

    rows = collect_test_metric_rows(log_root, metrics_relpath=metrics_relpath)
    if not rows:
        return pd.DataFrame(columns=['experiment_name', 'test_mae', 'test_mse'])

    df = pd.DataFrame(rows)
    if sort_by:
        valid_cols = [col for col in sort_by if col in df.columns]
        if valid_cols:
            df = df.sort_values(valid_cols)
    return df.reset_index(drop=True)
