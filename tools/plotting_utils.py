"""Matplotlib helpers shared by deprecated diagnostic scripts."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    'plot_scatter_with_fit',
    'plot_multiseries_panels',
    'plot_histograms',
]


plt.switch_backend('Agg')


def _prepare_path(path_like: Path | str) -> Path:
    path = Path(path_like).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_scatter_with_fit(
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: Path | str,
    annotate_corr: bool = True,
) -> Path:
    """Scatter plot with optional linear fit and Pearson annotation."""
    x = np.asarray(x, dtype=np.float32).ravel()
    y = np.asarray(y, dtype=np.float32).ravel()
    if x.shape != y.shape:
        raise ValueError('x and y must share shape for scatter plotting.')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, s=12, alpha=0.6, color='#3275a8')
    if len(x) > 1:
        coeffs = np.polyfit(x, y, deg=1)
        x_fit = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_fit, coeffs[0] * x_fit + coeffs[1], color='#d9534f', linewidth=1.5)
        if annotate_corr:
            corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
            ax.text(0.02, 0.95, f"r={corr:.3f}", transform=ax.transAxes, fontsize=10)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    save_path = _prepare_path(save_path)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_multiseries_panels(
    panels: Sequence[Mapping[str, np.ndarray]],
    suptitle: str,
    save_path: Path | str,
    time_axis: Iterable[float] | None = None,
) -> Path:
    """Plot stacked panels of timeseries dictionaries (e.g., query/pred/neighbors)."""
    num_panels = len(panels)
    fig, axes = plt.subplots(num_panels, 1, figsize=(8, 2.5 * num_panels), sharex=True)
    if num_panels == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels):
        for label, series in panel.items():
            series = np.asarray(series, dtype=np.float32)
            xs = np.arange(series.shape[0]) if time_axis is None else np.asarray(list(time_axis))
            ax.plot(xs[: series.shape[0]], series, label=label)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.2)
    axes[-1].set_xlabel('Time')
    fig.suptitle(suptitle)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_path = _prepare_path(save_path)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_histograms(data_dict: Mapping[str, np.ndarray], bins: int, title: str, save_path: Path | str) -> Path:
    """Plot multiple histograms on the same axes for quick distribution comparison."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in data_dict.items():
        ax.hist(np.asarray(values, dtype=np.float32).ravel(), bins=bins, alpha=0.4, label=label)
    ax.set(title=title, xlabel='Value', ylabel='Frequency')
    ax.legend()
    fig.tight_layout()
    save_path = _prepare_path(save_path)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path
