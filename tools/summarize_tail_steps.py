#!/usr/bin/env python3
"""Summarize ConcatRA RevIN step experiments and plot MSE/MAE vs tail step."""

from __future__ import annotations
import sys
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt

TAIL_PATTERN = re.compile(r"tail(\d+)")
METRIC_PATTERN = re.compile(r"Test MSE:\s*([0-9.]+),\s*Test MAE:\s*([0-9.]+)", re.IGNORECASE)


def parse_metrics(log_path: Path) -> Optional[Tuple[float, float]]:
    """Return (mse, mae) parsed from a log file, or None if not found."""
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    for line in reversed(lines):  # search from the end where final metrics are logged
        match = METRIC_PATTERN.search(line)
        if match:
            mse, mae = match.groups()
            return float(mse), float(mae)
    return None


def discover_runs(log_root: Path) -> Iterable[Tuple[int, Path]]:
    """Yield (tail_step, log_path) pairs for each run directory."""
    for item in sorted(log_root.iterdir()):
        if not item.is_dir():
            continue
        tail_match = TAIL_PATTERN.search(item.name)
        if not tail_match:
            continue
        tail_step = int(tail_match.group(1))
        log_path = item / "log.txt"
        if log_path.exists():
            yield tail_step, log_path


def collect_results(log_root: Path) -> List[Dict[str, float]]:
    """Collect metrics for all runs under log_root."""
    results: List[Dict[str, float]] = []
    for tail_step, log_path in discover_runs(log_root):
        metrics = parse_metrics(log_path)
        if metrics is None:
            continue
        mse, mae = metrics
        results.append({"tail_step": tail_step, "test_mse": mse, "test_mae": mae})
    return sorted(results, key=lambda x: x["tail_step"])


def plot_results(results: List[Dict[str, float]], output_path: Path, show: bool = False) -> None:
    """Plot MSE and MAE vs tail step and save to output_path."""
    tail_steps = [r["tail_step"] for r in results]
    mses = [r["test_mse"] for r in results]
    maes = [r["test_mae"] for r in results]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tail_steps, mses, marker="o", label="Test MSE")
    ax.plot(tail_steps, maes, marker="s", label="Test MAE")
    ax.set_xlabel("local_stat_tail_steps")
    ax.set_ylabel("Error")
    ax.set_title("ConcatRA RevINStep: Weather 720->96")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    if show:
        plt.show()


def print_table(results: List[Dict[str, float]]) -> None:
    """Print a simple text table to stdout."""
    if not results:
        print("No runs found with parsed metrics.")
        return

    header = f"{'tail_step':>10}  {'test_mse':>10}  {'test_mae':>10}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row['tail_step']:>10d}  {row['test_mse']:>10.4f}  {row['test_mae']:>10.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "logs" / "ConcatRA_RevINStep",
        help="Path to ConcatRA_RevINStep log directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "logs" / "ConcatRA_RevINStep" / "tail_step_summary.png",
        help="Where to save the plotted figure.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively after saving.",
    )
    args = parser.parse_args()

    results = collect_results(args.log_root)
    print_table(results)

    if results:
        plot_results(results, args.output, show=args.show)
        print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
