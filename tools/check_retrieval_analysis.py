#!/usr/bin/env python3
"""
Compare retrieval analysis reports across seq_len folders.

Scans a viz root such as `logs/retrieval_seq_len_analysis` for folders named
`seq_len_<N>` and loads `valid/report.json` and `test/report.json` from each.

It aggregates these metrics across seq_len and writes:
 - <viz_root>/summary/summary.json  (combined metrics per seq_len)
 - <viz_root>/summary/metrics_vs_seq_len.png (plots for selected metrics)

Metrics compared (default):
 - history_mse_all_mean
 - future_mse_all_mean
 - history_mse_top3_mean
 - future_mse_top3_mean

Usage:
  python tools/check_retrieval_analysis.py --viz_root ./logs/retrieval_seq_len_analysis

"""
from __future__ import annotations

import argparse
import json
import os
import glob
from typing import Dict, Any, List

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_METRICS = [
    'history_mse_all_mean',
    'future_mse_all_mean',
    'history_mse_top3_mean',
    'future_mse_top3_mean',
]


def find_seq_dirs(viz_root: str) -> List[str]:
    pattern = os.path.join(viz_root, 'seq_len_*')
    dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    # Sort by numeric seq_len
    def keyfn(p):
        base = os.path.basename(p)
        try:
            return int(base.split('_')[-1])
        except Exception:
            return 0
    dirs.sort(key=keyfn)
    return dirs


def load_report(report_path: str) -> Dict[str, Any]:
    if not os.path.exists(report_path):
        return {}
    try:
        with open(report_path, 'r') as f:
            return json.load(f)
    except Exception:
        return {}


def aggregate(viz_root: str, metrics: List[str]) -> Dict[int, Dict[str, Dict[str, float]]]:
    """Return mapping: seq_len -> { 'valid': {metric: value}, 'test': {metric: value} }
    Missing reports are left out or set to NaN.
    """
    seq_dirs = find_seq_dirs(viz_root)
    out: Dict[int, Dict[str, Dict[str, float]]] = {}
    for d in seq_dirs:
        base = os.path.basename(d)
        try:
            seq = int(base.split('_')[-1])
        except Exception:
            continue
        out[seq] = {'valid': {}, 'test': {}}
        for split in ('valid', 'test'):
            rpt = load_report(os.path.join(d, split, 'report.json'))
            for m in metrics:
                val = rpt.get(m, None)
                if val is None:
                    out[seq][split][m] = float('nan')
                else:
                    try:
                        out[seq][split][m] = float(val)
                    except Exception:
                        out[seq][split][m] = float('nan')
    return out


def plot_metrics(agg: Dict[int, Dict[str, Dict[str, float]]], metrics: List[str], viz_root: str) -> List[str]:
    seqs = sorted(agg.keys())
    summary_dir = os.path.join(viz_root, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    plot_paths: List[str] = []

    for metric in metrics:
        valid_vals = [agg[s]['valid'].get(metric, float('nan')) for s in seqs]
        test_vals = [agg[s]['test'].get(metric, float('nan')) for s in seqs]

        plt.figure(figsize=(8, 4))
        plt.plot(seqs, valid_vals, marker='o', label='valid')
        plt.plot(seqs, test_vals, marker='s', label='test')
        plt.xlabel('seq_len')
        plt.ylabel(metric)
        plt.title(f'{metric} vs seq_len')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend()
        p = os.path.join(summary_dir, f'{metric}_vs_seq_len.png')
        plt.tight_layout()
        plt.savefig(p)
        plt.close()
        plot_paths.append(p)

    # also save a small CSV-like summary
    csv_path = os.path.join(summary_dir, 'metrics_table.csv')
    with open(csv_path, 'w') as f:
        header = ['seq_len', 'split'] + metrics
        f.write(','.join(header) + '\n')
        for s in seqs:
            for split in ('valid', 'test'):
                row = [str(s), split] + [str(agg[s][split].get(m, '')) for m in metrics]
                f.write(','.join(row) + '\n')
    plot_paths.append(csv_path)

    return plot_paths


def plot_grid_summary(agg: Dict[int, Dict[str, Dict[str, float]]], viz_root: str) -> str:
    """Create a 2x2 grid plot for the four core metrics:
    [history_all, history_top3]
    [future_all,  future_top3]
    Saves as mse_summary_grid.png under viz_root/summary.
    """
    summary_dir = os.path.join(viz_root, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    seqs = sorted(agg.keys())
    # metrics mapping to subplot positions
    mapping = [
        ('history_mse_all_mean', 0, 0, 'History MSE (all)'),
        ('history_mse_top3_mean', 0, 1, 'History MSE (top-3)'),
        ('future_mse_all_mean', 1, 0, 'Future MSE (all)'),
        ('future_mse_top3_mean', 1, 1, 'Future MSE (top-3)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for metric, r, c, title in mapping:
        ax = axes[r, c]
        valid_vals = [agg[s]['valid'].get(metric, float('nan')) for s in seqs]
        test_vals = [agg[s]['test'].get(metric, float('nan')) for s in seqs]
        ax.plot(seqs, valid_vals, marker='o', label='valid')
        ax.plot(seqs, test_vals, marker='s', label='test')
        ax.set_title(title)
        ax.set_xlabel('seq_len')
        ax.set_ylabel(metric)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend()

    plt.tight_layout()
    out_path = os.path.join(summary_dir, 'mse_summary_grid.png')
    plt.savefig(out_path)
    plt.close()
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--viz_root', type=str, default='logs/traffic_retrieval_seq_len_analysis')
    p.add_argument('--metrics', type=str, nargs='*', default=DEFAULT_METRICS,
                   help='metrics to compare (defaults to history/future mse metrics)')
    p.add_argument('--out', type=str, default='', help='optional path to save combined JSON summary')
    args = p.parse_args()

    agg = aggregate(args.viz_root, args.metrics)
    if not agg:
        print('No seq_len directories found under', args.viz_root)
        return

    # Save combined summary
    summary_dir = os.path.join(args.viz_root, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    combined_path = args.out if args.out else os.path.join(summary_dir, 'summary.json')
    with open(combined_path, 'w') as f:
        json.dump(agg, f, indent=2)
    print('Wrote combined summary to', combined_path)

    # Plot and save
    plot_paths = plot_metrics(agg, args.metrics, args.viz_root)
    print('Saved plots and table to', os.path.join(args.viz_root, 'summary'))
    for pth in plot_paths:
        print('  ', pth)
    # also save a compact 2x2 grid summary image for the core MSE metrics
    try:
        grid_path = plot_grid_summary(agg, args.viz_root)
        print('Saved combined grid plot to', grid_path)
    except Exception as e:
        print('Failed to create combined grid plot:', e)


if __name__ == '__main__':
    main()
