#!/usr/bin/env python3
"""Quantify how retrieval quality drives RAG forecasting gains.

This script ingests paired result folders (RAG vs baseline) that mirror the
numpy outputs used by visualize_sample_comparison.py. For every test sample it
computes:
    * Retrieval error Q_ret: neighbor future vs ground truth
    * RAG error E_rag and baseline error E_base: model predictions vs ground truth
    * Performance gain ΔG = E_base - E_rag

The workflow performs:
    1) Correlation analysis (Pearson & Spearman) between Q_ret and E_rag
    2) Stratified gain analysis across retrieval quality quantiles
    3) Quadrant attribution of samples (Effective / Robust / Distracted / Under-utilized)

It also emits three publications-ready figures saved under --output_dir:
    * Scatter with regression between retrieval error and RAG error
    * Boxplot of performance gain per retrieval-quality quintile
    * CDF comparison of per-sample errors for RAG vs baseline
    * Difficulty-stratified comparison showing where RAG beats the baseline
    * Scatter of retrieval error vs performance gain (baseline - RAG)
    * Paired future/history retrieval-error scatters against RAG error and gain

Optional: with dataset arguments provided, the script will visualize up to
three representative samples per mechanism quadrant, including the input
history, retrieved neighbor trajectories, ground truth, and both model
forecasts.

All computations run on numpy/pandas with statistical tests from scipy.stats.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from data_provider.data_factory import data_provider
from run import build_arg_parser

sns.set_theme(style="whitegrid")


@dataclass
class ForecastResults:
    """Container for forecast tensors and optional retrieval auxiliaries."""

    preds: np.ndarray
    trues: np.ndarray
    indices: np.ndarray | None = None
    neighbor_fut: np.ndarray | None = None
    neighbor_hist: np.ndarray | None = None


def _load_array(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file is missing: {path}")
    return np.load(path)


def load_results(results_dir: str, expect_neighbors: bool) -> ForecastResults:
    """Load numpy tensors from a results directory."""

    preds = _load_array(os.path.join(results_dir, "test_pred.npy"))
    trues = _load_array(os.path.join(results_dir, "test_true.npy"))

    indices_path = os.path.join(results_dir, "test_indices.npy")
    indices = np.load(indices_path) if os.path.isfile(indices_path) else None

    neighbor_hist = neighbor_fut = None
    if expect_neighbors:
        hist_path = os.path.join(results_dir, "test_neighbor_hist.npy")
        neighbor_hist = _load_array(hist_path)
        fut_path = os.path.join(results_dir, "test_neighbor_fut.npy")
        neighbor_fut = _load_array(fut_path)

    return ForecastResults(preds=preds, trues=trues, indices=indices, neighbor_fut=neighbor_fut, neighbor_hist=neighbor_hist)


def _flatten_samples(tensor: np.ndarray) -> np.ndarray:
    """Reshape (N, ...) -> (N, -1) for sample-wise reduction."""

    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(tensor.shape[0], -1)


def compute_distance(a: np.ndarray, b: np.ndarray, metric: str = "mae") -> np.ndarray:
    """Compute per-sample error under a given metric."""

    diff = _flatten_samples(a - b)
    if metric == "mae":
        return np.mean(np.abs(diff), axis=1)
    if metric == "mse":
        return np.mean(np.square(diff), axis=1)
    if metric == "rmse":
        return np.sqrt(np.mean(np.square(diff), axis=1))
    raise ValueError(f"Unsupported distance metric: {metric}")


def _single_distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    return float(compute_distance(a[np.newaxis, ...], b[np.newaxis, ...], metric=metric)[0])


def build_analysis_frame(rag: ForecastResults, baseline: ForecastResults, metric: str) -> pd.DataFrame:
    if rag.trues.shape != baseline.trues.shape:
        raise ValueError("Ground-truth tensors differ between result directories")
    if rag.preds.shape != baseline.preds.shape:
        raise ValueError("Prediction tensors must align between RAG and baseline")
    if rag.neighbor_fut is None:
        raise ValueError("RAG directory must provide test_neighbor_fut.npy")

    retrieval_fut_error = compute_distance(rag.neighbor_fut, rag.trues, metric)
    rag_error = compute_distance(rag.preds, rag.trues, metric)
    baseline_error = compute_distance(baseline.preds, baseline.trues, metric)
    performance_gain = baseline_error - rag_error
    rag_error_mae = compute_distance(rag.preds, rag.trues, metric="mae")
    baseline_error_mae = compute_distance(baseline.preds, baseline.trues, metric="mae")

    if rag.indices is not None and baseline.indices is not None:
        if not np.array_equal(rag.indices, baseline.indices):
            raise ValueError("Sample indices mismatch between results")
        sample_ids = rag.indices.astype(int)
    else:
        sample_ids = np.arange(len(retrieval_fut_error))

    frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "retrieval_fut_error": retrieval_fut_error,
            "retrieval_error": retrieval_fut_error,
            "rag_error": rag_error,
            "baseline_error": baseline_error,
            "rag_error_mae": rag_error_mae,
            "baseline_error_mae": baseline_error_mae,
            "performance_gain": performance_gain,
            "row_idx": np.arange(len(sample_ids)),
        }
    )
    return frame


def correlation_analysis(frame: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Return Pearson and Spearman stats between Q_ret and E_rag."""

    # Academic intent: quantify whether retrieval quality predicts RAG accuracy both
    # linearly (Pearson) and monotonically (Spearman) to validate hypothesis H1.
    pearson_r, pearson_p = stats.pearsonr(frame["retrieval_error"], frame["rag_error"])
    spearman_r, spearman_p = stats.spearmanr(frame["retrieval_error"], frame["rag_error"])
    return {
        "pearson": {"r": float(pearson_r), "p_value": float(pearson_p)},
        "spearman": {"rho": float(spearman_r), "p_value": float(spearman_p)},
    }


def stratified_gain(frame: pd.DataFrame, bins: int) -> pd.DataFrame:
    """Quantize by retrieval error and summarize ΔG per bin."""

    # Academic intent: emulate a quasi-causal dose-response by comparing gains
    # across retrieval-quality strata ordered from best to worst.
    frame = frame.copy()
    quantized = pd.qcut(
        frame["retrieval_error"],
        q=bins,
        duplicates="drop",
    )
    if hasattr(quantized, "cat"):
        n_bins = len(quantized.cat.categories)
        labels = [f"Q{i+1}" for i in range(n_bins)]
        quantized = quantized.cat.rename_categories(labels)
    frame["retrieval_bin"] = quantized
    summary = (
        frame.groupby("retrieval_bin", observed=False)
        ["performance_gain"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    summary = summary.rename(columns={"mean": "mean_gain", "median": "median_gain"})
    return summary, frame


def quadrant_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Categorize samples by retrieval quality (median threshold) and gain sign."""

    median_q = frame["retrieval_error"].median()

    def label_row(row: pd.Series) -> str:
        good_retrieval = row["retrieval_error"] <= median_q
        positive_gain = row["performance_gain"] > 0
        if good_retrieval and positive_gain:
            return "Effective"
        if good_retrieval and not positive_gain:
            return "Under-utilized"
        if not good_retrieval and positive_gain:
            return "Robust"
        return "Distracted"

    # Academic intent: attribute each sample to mechanism-aware quadrants to
    # reveal how often retrieval helps vs hurts under varying quality regimes.
    frame = frame.copy()
    frame["quadrant"] = frame.apply(label_row, axis=1)
    order = ["Effective", "Under-utilized", "Robust", "Distracted"]
    counts = (
        frame["quadrant"].value_counts()
        .reindex(order)
        .dropna()
        .rename_axis("quadrant")
        .reset_index(name="count")
    )
    counts["percentage"] = 100.0 * counts["count"] / len(frame)
    return counts, frame, median_q


def _resolve_plot_channel(requested: int, total: int) -> int:
    idx = requested
    if idx < 0:
        idx = total + idx
    if idx < 0 or idx >= total:
        raise ValueError("plot_channel is out of range for the prediction tensors")
    return idx


def plot_scatter(frame: pd.DataFrame, output_path: str, corr_stats: Dict[str, Dict[str, float]]) -> None:
    """Scatter with regression to illustrate correlation between Q_ret and E_rag."""

    plt.figure(figsize=(7, 5))
    ax = sns.regplot(
        data=frame,
        x="retrieval_fut_error",
        y="rag_error",
        scatter_kws={"s": 25, "alpha": 0.6},
        line_kws={"color": "#d62728"},
    )
    ax.set_title("Retrieval Quality vs RAG Error")
    ax.set_xlabel("Retrieval Future Error $Q_{ret}^{(fut)}$")
    ax.set_ylabel("RAG Error $E_{rag}$")
    pearson = corr_stats["pearson"]["r"]
    spearman = corr_stats["spearman"]["rho"]
    ax.text(
        0.05,
        0.95,
        f"Pearson r = {pearson:.3f}\nSpearman ρ = {spearman:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gain_scatter(frame: pd.DataFrame, output_path: str) -> None:
    """Scatter showing how performance gain varies with retrieval error."""

    plt.figure(figsize=(7, 5))
    ax = sns.regplot(
        data=frame,
        x="retrieval_fut_error",
        y="performance_gain",
        scatter_kws={"s": 25, "alpha": 0.6},
        line_kws={"color": "#2ca02c"},
    )
    ax.set_title("Retrieval Future Error vs Performance Gain")
    ax.set_xlabel("Retrieval Future Error $Q_{ret}^{(fut)}$")
    ax.set_ylabel("Performance Gain ΔG (E_base - E_rag)")
    try:
        gain_r, gain_p = stats.pearsonr(frame["retrieval_fut_error"], frame["performance_gain"])
        text = f"Pearson r = {gain_r:.3f}\np-value = {gain_p:.3e}"
    except ValueError:
        text = "Pearson r undefined (constant values)"
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_hist_scatter(frame: pd.DataFrame, output_path: str) -> None:
    """Scatter showing retrieval history error vs RAG error."""

    plt.figure(figsize=(7, 5))
    ax = sns.regplot(
        data=frame,
        x="retrieval_hist_error",
        y="rag_error",
        scatter_kws={"s": 25, "alpha": 0.6},
        line_kws={"color": "#d62728"},
    )
    ax.set_title("Retrieval History Error vs RAG Error")
    ax.set_xlabel("Retrieval History Error $Q_{ret}^{(hist)}$")
    ax.set_ylabel("RAG Error $E_{rag}$")
    try:
        pearson, pval = stats.pearsonr(frame["retrieval_hist_error"], frame["rag_error"])
        text = f"Pearson r = {pearson:.3f}\np-value = {pval:.3e}"
    except ValueError:
        text = "Pearson r undefined (constant values)"
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_hist_gain_scatter(frame: pd.DataFrame, output_path: str) -> None:
    """Scatter showing retrieval history error vs performance gain."""

    plt.figure(figsize=(7, 5))
    ax = sns.regplot(
        data=frame,
        x="retrieval_hist_error",
        y="performance_gain",
        scatter_kws={"s": 25, "alpha": 0.6},
        line_kws={"color": "#2ca02c"},
    )
    ax.set_title("Retrieval History Error vs Performance Gain")
    ax.set_xlabel("Retrieval History Error $Q_{ret}^{(hist)}$")
    ax.set_ylabel("Performance Gain ΔG (E_base - E_rag)")
    try:
        pearson, pval = stats.pearsonr(frame["retrieval_hist_error"], frame["performance_gain"])
        text = f"Pearson r = {pearson:.3f}\np-value = {pval:.3e}"
    except ValueError:
        text = "Pearson r undefined (constant values)"
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gain_box(frame: pd.DataFrame, output_path: str) -> None:
    """Boxplot to illustrate causal trend across retrieval-quality bins."""

    if hasattr(frame["retrieval_bin"], "cat"):
        categories = list(frame["retrieval_bin"].cat.categories)
    else:
        categories = sorted(frame["retrieval_bin"].dropna().unique())
    palette = sns.color_palette("Blues", n_colors=len(categories))
    palette_map = dict(zip(categories, palette))
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(
        data=frame,
        x="retrieval_bin",
        y="performance_gain",
        hue="retrieval_bin",
        order=categories,
        palette=palette_map,
        dodge=False,
    )
    sns.stripplot(
        data=frame,
        x="retrieval_bin",
        y="performance_gain",
        hue="retrieval_bin",
        order=categories,
        palette=palette_map,
        dodge=False,
        alpha=0.25,
        size=3,
    )
    if ax.legend_ is not None:
        ax.legend_.remove()
    ax.axhline(0.0, linestyle="--", color="red", linewidth=1)
    ax.set_title("Performance Gain vs Retrieval Quality")
    ax.set_xlabel("Retrieval Quality (Quantiles)")
    ax.set_ylabel("ΔG = E_base - E_rag")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_error_distribution(frame: pd.DataFrame, output_path: str) -> None:
    """Compare per-sample error distributions between models via ECDF."""

    plt.figure(figsize=(7, 5))
    sns.ecdfplot(frame["rag_error"], label="RAG Error", linewidth=2)
    sns.ecdfplot(frame["baseline_error"], label="Baseline Error", linewidth=2)
    plt.title("Error Distribution Comparison")
    plt.xlabel("Per-sample error")
    plt.ylabel("CDF")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gate_scatter(frame: pd.DataFrame, output_path: str) -> float:
    plt.figure(figsize=(7, 5))
    ax = sns.regplot(
        data=frame,
        x="lookback_distance",
        y="performance_gain",
        scatter_kws={"s": 25, "alpha": 0.6},
        line_kws={"color": "#2ca02c"},
    )
    ax.set_title("Past Distance vs Future Gain")
    ax.set_xlabel("Look-back Distance (MAE)")
    ax.set_ylabel("Performance Gain ΔG")
    pearson, pval = stats.pearsonr(frame["lookback_distance"], frame["performance_gain"])
    ax.text(
        0.05,
        0.95,
        f"Pearson r = {pearson:.3f}\np-value = {pval:.3e}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return float(pearson)


def plot_volatility_bins(frame: pd.DataFrame, output_path: str) -> None:
    df = frame.dropna(subset=["input_volatility"]).copy()
    df["vol_bin"] = pd.qcut(df["input_volatility"], 10, labels=False, duplicates="drop")
    df = df.dropna(subset=["vol_bin"])
    df["vol_bin"] = df["vol_bin"].astype(int)
    summary = (
        df.groupby("vol_bin")
        .agg(
            mean_baseline=("baseline_error", "mean"),
            mean_rag=("rag_error", "mean"),
        )
        .reset_index()
        .sort_values("vol_bin")
    )
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x="vol_bin",
        y="mean_baseline",
        marker="o",
        label="Baseline Mean Error",
        color="#ff7f0e",
    )
    sns.lineplot(
        data=summary,
        x="vol_bin",
        y="mean_rag",
        marker="s",
        label="RAG Mean Error",
        color="#1f77b4",
    )
    plt.xticks(summary["vol_bin"], [f"Bin {b+1}" for b in summary["vol_bin"]])
    plt.xlabel("Input Volatility Decile")
    plt.ylabel("Mean Error")
    plt.title("Input Volatility vs Model Error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gate_heatmap(frame: pd.DataFrame, output_path: str) -> None:
    df = frame.dropna(subset=["lookback_distance", "input_volatility"]).copy()
    df["look_bin"] = pd.qcut(df["lookback_distance"], 10, labels=False, duplicates="drop")
    df["vol_bin"] = pd.qcut(df["input_volatility"], 10, labels=False, duplicates="drop")
    df = df.dropna(subset=["look_bin", "vol_bin"])
    df["look_bin"] = df["look_bin"].astype(int)
    df["vol_bin"] = df["vol_bin"].astype(int)
    pivot = (
        df.groupby(["vol_bin", "look_bin"])
        ["performance_gain"]
        .mean()
        .unstack()
        .sort_index()
    )
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        pivot,
        cmap="RdBu_r",
        center=0.0,
        cbar_kws={"label": "Mean ΔG"},
    )
    plt.xlabel("Look-back Distance Decile")
    plt.ylabel("Input Volatility Decile")
    plt.title("Gating Heatmap: Where RAG Wins")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
def difficulty_stratified_visual(frame: pd.DataFrame, output_path: str) -> tuple[float, float]:
    df = frame.dropna(subset=["baseline_error"]).copy()
    df["difficulty_decile"] = pd.qcut(df["baseline_error"], 10, labels=False, duplicates="drop")
    df = df.dropna(subset=["difficulty_decile"])
    df["difficulty_decile"] = df["difficulty_decile"].astype(int)
    grouped = df.groupby("difficulty_decile")
    summary = (
        grouped.agg(
            mean_baseline=("baseline_error_mae", "mean"),
            mean_rag=("rag_error_mae", "mean"),
            count=("baseline_error", "count"),
        )
        .reset_index()
        .sort_values("difficulty_decile")
    )
    if summary.empty:
        raise ValueError("Unable to compute difficulty deciles; baseline_error lacks variability")
    win_rates = grouped.apply(lambda grp: 100.0 * (grp["rag_error"] < grp["baseline_error"]).mean())
    summary["win_rate"] = summary["difficulty_decile"].map(win_rates)

    labels = []
    for i, decile in enumerate(summary["difficulty_decile"]):
        label = f"Decile {decile + 1}"
        if i == 0:
            label += " (Easy)"
        elif i == len(summary) - 1:
            label += " (Hard)"
        labels.append(label)
    summary["label"] = labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.lineplot(
        ax=axes[0],
        data=summary,
        x="difficulty_decile",
        y="mean_baseline",
        marker="o",
        color="#ff7f0e",
        label="Baseline Mean Error",
    )
    sns.lineplot(
        ax=axes[0],
        data=summary,
        x="difficulty_decile",
        y="mean_rag",
        marker="s",
        color="#1f77b4",
        label="RAG Mean Error",
    )
    axes[0].set_xticks(summary["difficulty_decile"])
    axes[0].set_xticklabels(summary["label"], rotation=45, ha="right")
    axes[0].set_xlabel("Difficulty Decile")
    axes[0].set_ylabel("Mean Prediction Error (MAE)")
    axes[0].set_title("Model Error by Difficulty")
    axes[0].legend()

    sns.barplot(
        ax=axes[1],
        data=summary,
        x="difficulty_decile",
        y="win_rate",
        color="#1f77b4",
    )
    axes[1].axhline(50, linestyle="--", color="gray", linewidth=1, label="50% Reference")
    axes[1].set_xticks(summary["difficulty_decile"])
    axes[1].set_xticklabels(summary["label"], rotation=45, ha="right")
    axes[1].set_xlabel("Difficulty Decile")
    axes[1].set_ylabel("RAG Win Rate (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("RAG Win Rate by Difficulty")
    axes[1].legend()

    fig.suptitle("Performance Stratified by Sample Difficulty")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    easy_rate = float(summary.iloc[0]["win_rate"])
    hard_rate = float(summary.iloc[-1]["win_rate"])
    return easy_rate, hard_rate


def attach_retrieval_hist_error(
    frame: pd.DataFrame,
    rag_results: ForecastResults,
    test_dataset,
    metric: str,
    channel: int,
) -> pd.DataFrame:
    if rag_results.neighbor_hist is None:
        raise ValueError("RAG directory must provide test_neighbor_hist.npy to compute history errors")
    errors = []
    for _, row in frame.iterrows():
        sample_id = int(row["sample_id"])
        if sample_id >= len(test_dataset):
            raise IndexError(f"Sample index {sample_id} exceeds dataset length {len(test_dataset)}")
        _, input_seq, _, _, _ = test_dataset[sample_id]
        input_seq = np.asarray(input_seq, dtype=np.float32)
        neighbor_hist = np.asarray(rag_results.neighbor_hist[int(row["row_idx"])] , dtype=np.float32)
        ch = channel
        if ch < 0:
            ch = min(input_seq.shape[1], neighbor_hist.shape[1]) + ch
        if ch < 0 or ch >= min(input_seq.shape[1], neighbor_hist.shape[1]):
            raise ValueError("plot_channel is out of range for history error computation")
        input_seq = input_seq[:, ch : ch + 1]
        neighbor_hist = neighbor_hist[:, ch : ch + 1]
        errors.append(_single_distance(input_seq, neighbor_hist, metric=metric))
    frame = frame.copy()
    frame["retrieval_hist_error"] = np.asarray(errors, dtype=np.float32)
    return frame


def compute_gate_features(
    frame: pd.DataFrame,
    rag_results: ForecastResults,
    test_dataset,
) -> pd.DataFrame:
    if rag_results.neighbor_hist is None:
        raise ValueError("RAG directory must provide test_neighbor_hist.npy to compute gate features")
    lookback = []
    volatility = []
    for _, row in frame.iterrows():
        sample_id = int(row["sample_id"])
        if sample_id >= len(test_dataset):
            raise IndexError(f"Sample index {sample_id} exceeds dataset length {len(test_dataset)}")
        _, input_seq, _, _, _ = test_dataset[sample_id]
        input_seq = np.asarray(input_seq, dtype=np.float32)
        neighbor_hist = np.asarray(rag_results.neighbor_hist[int(row["row_idx"])] , dtype=np.float32)
        channels = min(input_seq.shape[1], neighbor_hist.shape[1])
        x = input_seq[:, :channels]
        neigh = neighbor_hist[:, :channels]
        lookback.append(float(np.mean(np.abs(x - neigh))))
        volatility.append(float(np.mean(np.std(x, axis=0))))
    frame = frame.copy()
    frame["lookback_distance"] = np.asarray(lookback, dtype=np.float32)
    frame["input_volatility"] = np.asarray(volatility, dtype=np.float32)
    return frame


def generate_quadrant_visuals(
    frame: pd.DataFrame,
    rag_results: ForecastResults,
    baseline_results: ForecastResults,
    test_dataset,
    channel: int,
    output_dir: str,
    samples_per_quadrant: int,
    rag_label: str,
    baseline_label: str,
) -> None:
    if rag_results.neighbor_hist is None or rag_results.neighbor_fut is None:
        raise ValueError("Quadrant visualization requires neighbor history and future arrays")
    os.makedirs(output_dir, exist_ok=True)
    quadrants = ["Effective", "Under-utilized", "Robust", "Distracted"]
    for quadrant in quadrants:
        quad_df = frame[frame["quadrant"] == quadrant]
        if quad_df.empty:
            continue
        quad_df = _rank_quadrant_samples(quad_df, quadrant).head(samples_per_quadrant)
        for _, row in quad_df.iterrows():
            sample_id = int(row["sample_id"])
            row_idx = int(row["row_idx"])
            _plot_quadrant_sample(
                sample_id,
                row_idx,
                quadrant,
                channel,
                rag_results,
                baseline_results,
                test_dataset,
                output_dir,
                rag_label,
                baseline_label,
            )


def generate_decile_visuals(
    frame: pd.DataFrame,
    rag_results: ForecastResults,
    baseline_results: ForecastResults,
    test_dataset,
    channel: int,
    output_dir: str,
    samples_per_decile: int,
    rag_label: str,
    baseline_label: str,
) -> None:
    if rag_results.neighbor_hist is None or rag_results.neighbor_fut is None:
        raise ValueError("Decile visualization requires neighbor history and future arrays")
    os.makedirs(output_dir, exist_ok=True)
    selected_deciles = [0, 4, 9]
    for decile in selected_deciles:
        decile_df = frame[frame["difficulty_decile"] == decile]
        if decile_df.empty:
            continue
        decile_df = decile_df.sort_values("baseline_error").head(samples_per_decile)
        for _, row in decile_df.iterrows():
            sample_id = int(row["sample_id"])
            row_idx = int(row["row_idx"])
            _plot_decile_sample(
                sample_id,
                row_idx,
                decile,
                channel,
                rag_results,
                baseline_results,
                test_dataset,
                output_dir,
                rag_label,
                baseline_label,
            )


def _rank_quadrant_samples(frame: pd.DataFrame, quadrant: str) -> pd.DataFrame:
    if quadrant == "Effective":
        return frame.sort_values(["retrieval_error", "performance_gain"], ascending=[True, False])
    if quadrant == "Under-utilized":
        return frame.sort_values(["retrieval_error", "performance_gain"], ascending=[True, True])
    if quadrant == "Robust":
        return frame.sort_values(["retrieval_error", "performance_gain"], ascending=[False, False])
    if quadrant == "Distracted":
        return frame.sort_values(["retrieval_error", "performance_gain"], ascending=[False, True])
    return frame


def _plot_quadrant_sample(
    sample_id: int,
    row_idx: int,
    quadrant: str,
    channel: int,
    rag_results: ForecastResults,
    baseline_results: ForecastResults,
    test_dataset,
    output_dir: str,
    rag_label: str,
    baseline_label: str,
) -> None:
    if sample_id >= len(test_dataset):
        raise IndexError(f"Sample index {sample_id} exceeds dataset length {len(test_dataset)}")
    _, input_seq, _, _, _ = test_dataset[sample_id]
    input_seq = np.asarray(input_seq, dtype=np.float32)
    neighbor_hist = np.asarray(rag_results.neighbor_hist[row_idx], dtype=np.float32)
    neighbor_fut = np.asarray(rag_results.neighbor_fut[row_idx], dtype=np.float32)
    pred_rag = np.asarray(rag_results.preds[row_idx], dtype=np.float32)
    pred_base = np.asarray(baseline_results.preds[row_idx], dtype=np.float32)
    truth = np.asarray(rag_results.trues[row_idx], dtype=np.float32)

    time_hist = np.arange(input_seq.shape[0])
    time_future = np.arange(pred_rag.shape[0])

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), constrained_layout=True)

    axes[0].plot(time_hist, input_seq[:, channel], label="Input History", color="#1f77b4")
    axes[0].plot(time_hist, neighbor_hist[:, channel], label="Neighbor History", color="#ff7f0e", linestyle="--")
    axes[0].set_title(f"{quadrant}: Input vs Neighbor History (channel {channel})")
    axes[0].set_xlabel("History step")
    axes[0].set_ylabel("Value")
    axes[0].legend()

    axes[1].plot(time_future, pred_rag[:, channel], label=f"{rag_label} Forecast", color="#d62728")
    axes[1].plot(time_future, pred_base[:, channel], label=f"{baseline_label} Forecast", color="#2ca02c")
    axes[1].plot(time_future, neighbor_fut[:, channel], label="Neighbor Future", color="#ff7f0e", linestyle=":")
    axes[1].plot(time_future, truth[:, channel], label="Ground Truth", color="#1f77b4")
    axes[1].set_title("Future Trajectories vs Ground Truth")
    axes[1].set_xlabel("Forecast step")
    axes[1].set_ylabel("Value")
    axes[1].legend()

    axes[2].plot(time_future, (pred_rag - truth)[:, channel], label=f"{rag_label} Residual", color="#d62728")
    axes[2].plot(time_future, (pred_base - truth)[:, channel], label=f"{baseline_label} Residual", color="#2ca02c")
    axes[2].set_title("Residuals (prediction - ground truth)")
    axes[2].set_xlabel("Forecast step")
    axes[2].set_ylabel("Error")
    axes[2].legend()

    fig.suptitle(f"{quadrant} Sample {sample_id}")
    slug = quadrant.lower().replace(" ", "_").replace("-", "_")
    output_path = os.path.join(output_dir, f"quadrant_{slug}_sample_{sample_id}.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_decile_sample(
    sample_id: int,
    row_idx: int,
    decile: int,
    channel: int,
    rag_results: ForecastResults,
    baseline_results: ForecastResults,
    test_dataset,
    output_dir: str,
    rag_label: str,
    baseline_label: str,
) -> None:
    if sample_id >= len(test_dataset):
        raise IndexError(f"Sample index {sample_id} exceeds dataset length {len(test_dataset)}")
    _, input_seq, _, _, _ = test_dataset[sample_id]
    input_seq = np.asarray(input_seq, dtype=np.float32)
    neighbor_hist = np.asarray(rag_results.neighbor_hist[row_idx], dtype=np.float32)
    neighbor_fut = np.asarray(rag_results.neighbor_fut[row_idx], dtype=np.float32)
    pred_rag = np.asarray(rag_results.preds[row_idx], dtype=np.float32)
    pred_base = np.asarray(baseline_results.preds[row_idx], dtype=np.float32)
    truth = np.asarray(rag_results.trues[row_idx], dtype=np.float32)

    time_hist = np.arange(input_seq.shape[0])
    time_future = np.arange(pred_rag.shape[0])

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), constrained_layout=True)

    axes[0].plot(time_hist, input_seq[:, channel], label="Input History", color="#1f77b4")
    axes[0].plot(time_hist, neighbor_hist[:, channel], label="Neighbor History", color="#ff7f0e", linestyle="--")
    axes[0].set_title(f"Decile {decile+1}: Input vs Neighbor History (channel {channel})")
    axes[0].set_xlabel("History step")
    axes[0].set_ylabel("Value")
    axes[0].legend()

    axes[1].plot(time_future, pred_rag[:, channel], label=f"{rag_label} Forecast", color="#d62728")
    axes[1].plot(time_future, pred_base[:, channel], label=f"{baseline_label} Forecast", color="#2ca02c")
    axes[1].plot(time_future, neighbor_fut[:, channel], label="Neighbor Future", color="#ff7f0e", linestyle=":")
    axes[1].plot(time_future, truth[:, channel], label="Ground Truth", color="#1f77b4")
    axes[1].set_title("Future Trajectories vs Ground Truth")
    axes[1].set_xlabel("Forecast step")
    axes[1].set_ylabel("Value")
    axes[1].legend()

    axes[2].plot(time_future, (pred_rag - truth)[:, channel], label=f"{rag_label} Residual", color="#d62728")
    axes[2].plot(time_future, (pred_base - truth)[:, channel], label=f"{baseline_label} Residual", color="#2ca02c")
    axes[2].set_title("Residuals (prediction - ground truth)")
    axes[2].set_xlabel("Forecast step")
    axes[2].set_ylabel("Error")
    axes[2].legend()

    fig.suptitle(f"Decile {decile+1} Sample {sample_id}")
    output_path = os.path.join(output_dir, f"decile_{decile+1}_sample_{sample_id}.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_summary(
    output_dir: str,
    corr_stats: Dict[str, Dict[str, float]],
    bin_stats: pd.DataFrame,
    quadrant_stats: pd.DataFrame,
    median_threshold: float,
) -> None:
    summary = {
        "correlations": corr_stats,
        "bin_summary": bin_stats.to_dict(orient="records"),
        "quadrant_summary": {
            "threshold_retrieval": median_threshold,
            "categories": quadrant_stats.to_dict(orient="records"),
        },
    }
    json_path = os.path.join(output_dir, "analysis_summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def parse_args() -> argparse.Namespace:
    parent = build_arg_parser(add_help=False)
    parser = argparse.ArgumentParser(
        description="Analyze retrieval quality vs RAG gains",
        parents=[parent],
        conflict_handler="resolve",
    )
    parser.add_argument("--rag_results_dir", required=True, help="Directory with RAG npy outputs")
    parser.add_argument("--baseline_results_dir", required=True, help="Directory with baseline npy outputs")
    parser.add_argument("--output_dir", default="./test_results/rag_analysis", help="Where to store figures and stats")
    parser.add_argument(
        "--distance_metric",
        choices=["mae", "mse", "rmse"],
        default="mae",
        help="Per-sample distance metric D(a, b)",
    )
    parser.add_argument("--num_bins", type=int, default=5, help="Number of quantile bins for stratified analysis")
    parser.add_argument("--enable_quadrant_viz", action="store_true", help="Render sample plots for each quadrant")
    parser.add_argument("--samples_per_quadrant", type=int, default=3, help="How many samples to visualize per quadrant")
    parser.add_argument("--quadrant_viz_dir", default=None, help="Directory to store quadrant figures (defaults to output_dir/quadrant_samples)")
    parser.add_argument(
        "--plot_channel",
        type=int,
        default=-1,
        help="Channel index used in quadrant visualization (-1 means last channel)",
    )
    parser.add_argument("--rag_label", default="RAG", help="Legend label for the RAG model")
    parser.add_argument("--baseline_label", default="Baseline", help="Legend label for the baseline model")
    parser.add_argument("--seed", type=int, default=2024, help="Reserved random seed (for compatibility)")
    parser.add_argument("--disable_decile_viz", action="store_true", help="Disable decile visualization")
    parser.add_argument("--decile_viz_dir", default=None, help="Directory to store decile figures (defaults to output_dir/decile_samples)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load paired result tensors to enable sample-aligned comparisons.
    rag_results = load_results(args.rag_results_dir, expect_neighbors=True)
    baseline_results = load_results(args.baseline_results_dir, expect_neighbors=False)
    test_dataset, _ = data_provider(args, flag="test")

    # Derive per-sample errors and gains that drive all downstream analyses.
    frame = build_analysis_frame(rag_results, baseline_results, metric=args.distance_metric)
    hist_channel = _resolve_plot_channel(args.plot_channel, rag_results.preds.shape[-1])
    frame = attach_retrieval_hist_error(frame, rag_results, test_dataset, metric=args.distance_metric, channel=hist_channel)
    frame = compute_gate_features(frame, rag_results, test_dataset)
    # Hypothesis test: retrieval quality correlates with RAG error.
    corr_stats = correlation_analysis(frame)
    # Quantile binning approximates causal effect as retrieval worsens.
    bin_stats, frame_with_bins = stratified_gain(frame, args.num_bins)
    # Mechanistic attribution identifies when retrieval helps or harms.
    quadrant_stats, frame_with_quadrants, median_threshold = quadrant_analysis(frame_with_bins)

    frame_with_quadrants["difficulty_decile"] = pd.qcut(frame_with_quadrants["baseline_error"], 10, labels=False, duplicates="drop")

    scatter_path = os.path.join(args.output_dir, "scatter_retrieval_vs_rag.png")
    gain_scatter_path = os.path.join(args.output_dir, "scatter_retrieval_vs_gain.png")
    hist_scatter_path = os.path.join(args.output_dir, "scatter_hist_vs_rag.png")
    hist_gain_scatter_path = os.path.join(args.output_dir, "scatter_hist_vs_gain.png")
    gate_scatter_path = os.path.join(args.output_dir, "gate_feature_analysis_1.png")
    gate_volatility_path = os.path.join(args.output_dir, "gate_feature_analysis_2.png")
    gate_heatmap_path = os.path.join(args.output_dir, "gate_feature_analysis_3.png")
    bin_box_path = os.path.join(args.output_dir, "box_gain_vs_quality.png")
    cdf_path = os.path.join(args.output_dir, "cdf_error_comparison.png")

    plot_scatter(frame, scatter_path, corr_stats)
    plot_gain_scatter(frame_with_quadrants, gain_scatter_path)
    plot_hist_scatter(frame_with_quadrants, hist_scatter_path)
    plot_hist_gain_scatter(frame_with_quadrants, hist_gain_scatter_path)
    plot_gain_box(frame_with_bins, bin_box_path)
    plot_error_distribution(frame, cdf_path)
    difficulty_path = os.path.join(args.output_dir, "difficulty_stratified_analysis.png")
    easy_win_rate, hard_win_rate = difficulty_stratified_visual(frame_with_quadrants, difficulty_path)
    pearson_gate = plot_gate_scatter(frame_with_quadrants, gate_scatter_path)
    plot_volatility_bins(frame_with_quadrants, gate_volatility_path)
    plot_gate_heatmap(frame_with_quadrants, gate_heatmap_path)

    save_summary(args.output_dir, corr_stats, bin_stats, quadrant_stats, median_threshold)

    frame_path = os.path.join(args.output_dir, "per_sample_metrics.csv")
    frame_with_quadrants.to_csv(frame_path, index=False)

    if args.enable_quadrant_viz:
        channel_idx = hist_channel
        viz_dir = args.quadrant_viz_dir or os.path.join(args.output_dir, "quadrant_samples")
        generate_quadrant_visuals(
            frame_with_quadrants,
            rag_results,
            baseline_results,
            test_dataset,
            channel_idx,
            viz_dir,
            args.samples_per_quadrant,
            args.rag_label,
            args.baseline_label,
        )

    if not args.disable_decile_viz:
        viz_dir = args.decile_viz_dir or os.path.join(args.output_dir, "decile_samples")
        generate_decile_visuals(
            frame_with_quadrants,
            rag_results,
            baseline_results,
            test_dataset,
            hist_channel,
            viz_dir,
            args.samples_per_quadrant,
            args.rag_label,
            args.baseline_label,
        )

    print("Correlation stats:", json.dumps(corr_stats, indent=2))
    print("\nQuantile gain summary:")
    print(bin_stats.to_string(index=False))
    print("\nQuadrant attribution (% of samples):")
    print(quadrant_stats.to_string(index=False))
    print(
        f"\nRAG win rate progression: easiest decile = {easy_win_rate:.2f}% vs hardest decile = {hard_win_rate:.2f}%"
    )
    print(f"Pearson(lookback_distance, ΔG) = {pearson_gate:.3f}")
    print(f"\nArtifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
