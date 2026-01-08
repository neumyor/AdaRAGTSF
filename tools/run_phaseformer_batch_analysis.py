#!/usr/bin/env python3
"""Batch runner for PhaseFormer experiments.

Iterates over experiment folders located under logs/PhaseFormer/192-96-new_phaseformer,
computes difficulty files via generate_difficulty.py, and then launches
analyze_neighbor_future_error.py for each run.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[0]
EXPERIMENT_ROOT = PROJECT_ROOT / "logs" / "PhaseFormer" / "192-96-new_phaseformer"
GEN_DIFFICULTY = PROJECT_ROOT / "tools" / "generate_difficulty.py"
ANALYZE_NEIGHBOR = PROJECT_ROOT / "tools" / "analyze_neighbor_future_error.py"

DATASET_MAPPINGS = (
    ("TrafficTop30", {"dataset_label": "TrafficTop30", "builder_key": "traffic_top30"}),
    ("ElectricityTop30", {"dataset_label": "ElectricityTop30", "builder_key": "electricity_top30"}),
    ("Weather", {"dataset_label": "Weather", "builder_key": "weather"}),
    ("ETTm1", {"dataset_label": "ETTm1", "builder_key": "ettm1"}),
)


def detect_dataset_config(run_name: str) -> dict:
    for token, cfg in DATASET_MAPPINGS:
        if token in run_name:
            return cfg
    raise ValueError(f"Unable to detect dataset config for {run_name}")


def run_command(cmd):
    print(f"\n[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def process_experiment(exp_path: Path) -> None:
    cfg = detect_dataset_config(exp_path.name)
    results_dir = exp_path / "results"
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory missing: {results_dir}")

    difficulty_dir = exp_path / "difficulty"
    difficulty_dir.mkdir(parents=True, exist_ok=True)

    diff_cmd = [
        sys.executable,
        str(GEN_DIFFICULTY),
        "--results-dir",
        str(results_dir),
        "--dataset",
        cfg["dataset_label"],
        "--output-dir",
        str(difficulty_dir),
        "--metric",
        "mse",
    ]
    run_command(diff_cmd)

    difficulty_path = difficulty_dir / f"{cfg['dataset_label']}_test_error_channel_difficulty.npz"
    plot_dir = exp_path / "retrieval_analysis"
    plot_dir.mkdir(parents=True, exist_ok=True)

    analyze_cmd = [
        sys.executable,
        str(ANALYZE_NEIGHBOR),
        "--difficulty-path",
        str(difficulty_path),
        "--result-dir",
        str(results_dir),
        "--plot-dir",
        str(plot_dir),
        "--error-metric",
        "mse",
        "--viz-top",
        "50",
        "--model-type",
        "tail_focus",
        "--dataset",
        cfg["builder_key"],
    ]
    run_command(analyze_cmd)


def main() -> None:
    if not EXPERIMENT_ROOT.exists():
        raise FileNotFoundError(f"Experiment root not found: {EXPERIMENT_ROOT}")

    experiments = sorted(p for p in EXPERIMENT_ROOT.iterdir() if p.is_dir())
    if not experiments:
        raise RuntimeError(f"No experiment directories found in {EXPERIMENT_ROOT}")

    for exp_dir in experiments:
        print(f"\n=== Processing {exp_dir.name} ===")
        process_experiment(exp_dir)


if __name__ == "__main__":
    main()
