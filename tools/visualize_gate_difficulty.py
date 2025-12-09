#!/usr/bin/env python3
"""Visualize the relationship between sample difficulty, gating values, and losses."""

import argparse
import csv
import os
import random
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import torch

import sys
from pathlib import Path
from types import MethodType
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp.exp_long_term_forecasting import (  # noqa: E402
    Exp_Long_Term_Forecast,
    RETRIEVAL_MODELS,
)
from run import _configure_device, build_arg_parser  # noqa: E402


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_log_dir(args: argparse.Namespace) -> None:
    ckpt = getattr(args, "eval_checkpoint", "").strip()
    if not ckpt:
        raise SystemExit("--eval_checkpoint is required for this visualization script")
    ckpt = os.path.abspath(os.path.expanduser(ckpt))
    if not os.path.isfile(ckpt):
        raise SystemExit(f"Checkpoint file not found: {ckpt}")
    if not getattr(args, "log_dir", None):
        parent = os.path.dirname(ckpt)
        if os.path.basename(parent) == "checkpoints":
            parent = os.path.dirname(parent)
        args.log_dir = parent
    args.eval_checkpoint = ckpt


def _ensure_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def _corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def _collect_gate_stats(
    exp: Exp_Long_Term_Forecast,
    mode: str,
    sample_limit: int,
    gate_override_threshold: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    data_attr = f"{mode}_data"
    loader_attr = f"{mode}_loader"
    data_obj = getattr(exp, data_attr, None)
    data_loader = getattr(exp, loader_attr, None)
    if data_obj is None or data_loader is None:
        raise RuntimeError(f"Missing {mode} data or loader; build the experiment first")

    backend = exp.model.module if isinstance(exp.model, torch.nn.DataParallel) else exp.model
    device = exp.device
    exp.model.eval()

    override_active = (
        gate_override_threshold is not None
        and hasattr(backend, "_compute_difficulty_gate")
    )
    if override_active:
        original_gate_fn = backend._compute_difficulty_gate

        def _patched_gate(self, difficulty_values, batch_size, device):
            gate = original_gate_fn(difficulty_values, batch_size, device)
            if difficulty_values is None:
                return gate
            mask = difficulty_values.view(batch_size, 1, 1) < float(gate_override_threshold)
            if not torch.any(mask):
                return gate
            gate = gate.clone()
            gate[mask.expand_as(gate)] = 0.0
            return gate

        backend._compute_difficulty_gate = MethodType(_patched_gate, backend)

    indices: List[int] = []
    gates: List[float] = []
    difficulties: List[float] = []
    losses_mse: List[float] = []
    losses_mae: List[float] = []

    collected = 0

    try:
        with torch.no_grad():
            for batch in data_loader:
                index, batch_x, batch_y, batch_x_mark, batch_y_mark = batch
                if not torch.is_tensor(index):
                    index = torch.as_tensor(index, dtype=torch.long)
                batch_size = batch_x.size(0)
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                batch_x_mark = batch_x_mark.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)

                dec_inp = torch.zeros_like(batch_y[:, -exp.args.pred_len :, :]).float()
                dec_inp = torch.cat([
                    batch_y[:, : exp.args.label_len, :],
                    dec_inp,
                ], dim=1).float().to(device)

                if exp.args.model in RETRIEVAL_MODELS:
                    outputs = exp.model(batch_x, index, mode=mode)
                else:
                    outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if exp.args.features == "MS" else 0
                outputs = outputs[:, -exp.args.pred_len :, :]
                batch_y_tail = batch_y[:, -exp.args.pred_len :, :]

                outputs_np = outputs.detach().cpu().numpy()
                batch_y_np = batch_y_tail.detach().cpu().numpy()
                if getattr(data_obj, "scale", False) and getattr(exp.args, "inverse", False):
                    shape = outputs_np.shape
                    outputs_np = data_obj.inverse_transform(
                        outputs_np.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)
                    batch_y_np = data_obj.inverse_transform(
                        batch_y_np.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)

                outputs_np = outputs_np[:, :, f_dim:]
                batch_y_np = batch_y_np[:, :, f_dim:]
                diff_np = outputs_np - batch_y_np
                mse_np = np.mean(np.square(diff_np), axis=(1, 2))
                mae_np = np.mean(np.abs(diff_np), axis=(1, 2))

                if hasattr(backend, "_fetch_batch_difficulty"):
                    diff_tensor = backend._fetch_batch_difficulty(index, mode, device)
                else:
                    diff_tensor = None
                if diff_tensor is None:
                    diff_arr = np.full(batch_size, np.nan, dtype=np.float32)
                else:
                    diff_arr = diff_tensor.detach().cpu().numpy()

                if hasattr(backend, "_compute_difficulty_gate"):
                    gate_tensor = backend._compute_difficulty_gate(diff_tensor, batch_size, device)
                    gate_arr = gate_tensor.view(batch_size).detach().cpu().numpy()
                else:
                    gate_arr = np.ones(batch_size, dtype=np.float32)

                index_arr = index.detach().cpu().numpy().reshape(-1)

                indices.append(index_arr)
                gates.append(gate_arr)
                difficulties.append(diff_arr)
                losses_mse.append(mse_np)
                losses_mae.append(mae_np)

                collected += batch_size
                if 0 < sample_limit <= collected:
                    break
    finally:
        if override_active:
            backend._compute_difficulty_gate = original_gate_fn

    idx_full = np.concatenate(indices, axis=0)
    gate_full = np.concatenate(gates, axis=0)
    diff_full = np.concatenate(difficulties, axis=0)
    mse_full = np.concatenate(losses_mse, axis=0)
    mae_full = np.concatenate(losses_mae, axis=0)

    if sample_limit > 0 and sample_limit < idx_full.size:
        idx_full = idx_full[:sample_limit]
        gate_full = gate_full[:sample_limit]
        diff_full = diff_full[:sample_limit]
        mse_full = mse_full[:sample_limit]
        mae_full = mae_full[:sample_limit]

    return {
        "indices": idx_full,
        "gates": gate_full,
        "difficulties": diff_full,
        "mse": mse_full,
        "mae": mae_full,
    }


def _write_csv(path: str, stats: Dict[str, np.ndarray]) -> None:
    _ensure_dir(path)
    header = ["index", "difficulty", "gate", "mse", "mae"]

    def _format_value(val) -> str:
        if isinstance(val, (float, int, np.floating, np.integer)):
            return f"{float(val):.6f}"
        return str(val)

    with open(path, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for row in zip(
            stats["indices"],
            stats["difficulties"],
            stats["gates"],
            stats["mse"],
            stats["mae"],
        ):
            writer.writerow([_format_value(val) for val in row])


def _analyze_gate_behavior(
    stats: Dict[str, np.ndarray],
    num_bins: int = 10,
) -> Dict[str, Optional[np.ndarray]]:
    difficulties = stats["difficulties"].astype(np.float32)
    gates = stats["gates"].astype(np.float32)
    losses = stats["mae"].astype(np.float32)

    mask_gate0 = gates == 0
    mask_gate1 = gates == 1

    coeffs = None
    predicted_gate1 = None
    if np.sum(mask_gate0) > 1 and np.sum(mask_gate1) > 0:
        coeffs = np.polyfit(difficulties[mask_gate0], losses[mask_gate0], 1)
        predicted_gate1 = coeffs[0] * difficulties[mask_gate1] + coeffs[1]

    bin_centers = np.array([])
    ratios = np.array([])
    intersect = None
    overall_ratio = None
    if predicted_gate1 is not None:
        diffs_gate1 = difficulties[mask_gate1]
        unique_bins = min(num_bins, max(1, np.sum(mask_gate1)))
        bins = np.quantile(diffs_gate1, np.linspace(0, 1, unique_bins + 1))
        # Ensure bins are strictly increasing to avoid empty intervals
        bins = np.unique(bins)
        if bins.size > 1:
            bin_indices = np.digitize(diffs_gate1, bins, right=True) - 1
            bin_indices = np.clip(bin_indices, 0, bins.size - 2)
            centers_list: List[float] = []
            ratio_list: List[float] = []
            for i in range(bins.size - 1):
                mask_bin = bin_indices == i
                if np.sum(mask_bin) == 0:
                    continue
                ratio = np.mean(losses[mask_gate1][mask_bin] < predicted_gate1[mask_bin])
                ratio_list.append(float(ratio))
                centers_list.append(float((bins[i] + bins[i + 1]) / 2))
            if ratio_list:
                bin_centers = np.asarray(centers_list, dtype=np.float32)
                ratios = np.asarray(ratio_list, dtype=np.float32)
                if ratios.size > 1:
                    if np.nanmin(ratios) <= 0.5 <= np.nanmax(ratios):
                        intersect = float(np.interp(0.5, ratios, bin_centers))
        overall_ratio = float(np.mean(losses[mask_gate1] < predicted_gate1)) if predicted_gate1.size else None

    return {
        "mask_gate0": mask_gate0,
        "mask_gate1": mask_gate1,
        "coeffs": coeffs,
        "predicted_gate1": predicted_gate1,
        "bin_centers": bin_centers,
        "ratios": ratios,
        "intersect": intersect,
        "overall_ratio": overall_ratio,
    }


def _plot_relationships(
    path: str,
    stats: Dict[str, np.ndarray],
    analysis: Dict[str, Optional[np.ndarray]],
    override_stats: Optional[Dict[str, np.ndarray]],
    override_threshold: Optional[float],
    dpi: int,
) -> None:
    _ensure_dir(path)
    difficulties = stats["difficulties"].astype(np.float32)
    gates = stats["gates"].astype(np.float32)
    losses = stats["mae"].astype(np.float32)

    if not np.isfinite(gates).any():
        print("No finite gate values found; skipping plot generation")
        return

    mask_gate0 = analysis["mask_gate0"]
    mask_gate1 = analysis["mask_gate1"]
    predicted_losses_gate1 = analysis.get("predicted_gate1")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Left plot: Loss vs Difficulty
    sc = axes[0].scatter(difficulties, losses, c=gates, cmap="plasma", s=12, alpha=0.6)
    axes[0].set_xlabel("Difficulty")
    axes[0].set_ylabel("Per-sample MAE")
    axes[0].set_title(f"Loss vs Difficulty (r={_corrcoef(difficulties, losses):.3f})")
    fig.colorbar(sc, ax=axes[0], label="Gate value")

    # Add predicted MAE for gate=1 samples
    if predicted_losses_gate1 is not None and predicted_losses_gate1.size:
        axes[0].scatter(difficulties[mask_gate1], predicted_losses_gate1, color='orange', marker='x', s=12, alpha=0.6, label='Predicted MAE for gate=1')
        axes[0].legend()

    bin_centers = analysis.get("bin_centers")
    if bin_centers is None:
        bin_centers = np.array([])
    ratios = analysis.get("ratios")
    if ratios is None:
        ratios = np.array([])
    intersect_diff = analysis.get("intersect") if analysis else None

    if bin_centers.size and ratios.size:
        axes[1].plot(bin_centers, ratios, 'b-o', markersize=4)
        axes[1].set_xlabel("Difficulty (binned)")
        axes[1].set_ylabel("Fraction where Actual < Predicted")
        axes[1].set_title("Fraction Actual < Predicted vs Difficulty")
        axes[1].set_ylim(0, 1)
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0.5, color='red', linestyle='--', label='y=0.5')
        if intersect_diff is not None:
            axes[1].plot(intersect_diff, 0.5, 'ro', markersize=6, label=f'Intersect at difficulty={intersect_diff:.4f}')
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, 'No data', transform=axes[1].transAxes, ha='center')

    # Right plot: Actual re-test after forcing gate=0 below threshold
    if override_stats is not None and override_stats["indices"].size:
        override_diffs = override_stats["difficulties"].astype(np.float32)
        override_losses = override_stats["mae"].astype(np.float32)
        override_gates = override_stats["gates"].astype(np.float32)
        sc2 = axes[2].scatter(override_diffs, override_losses, c=override_gates, cmap="plasma", s=12, alpha=0.6)
        axes[2].set_xlabel("Difficulty")
        axes[2].set_ylabel("Per-sample MAE")
        if override_threshold is not None:
            axes[2].set_title(
                f"Loss vs Difficulty (gate=0 if diff<{override_threshold:.4f})"
            )
            axes[2].axvline(x=override_threshold, color='red', linestyle='--', label=f'difficulty={override_threshold:.4f}')
            axes[2].legend()
        else:
            axes[2].set_title("Loss vs Difficulty (override run)")
        fig.colorbar(sc2, ax=axes[2], label="Gate value")
    else:
        axes[2].text(0.5, 0.5, 'Override unavailable', transform=axes[2].transAxes, ha='center')

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    seed_everything()
    parser = build_arg_parser()
    parser.description = "Visualize gating vs difficulty vs loss on the test split"
    parser.add_argument(
        "--output_path",
        type=str,
        default="./logs/gate_difficulty_plot.png",
        help="Path to save the scatter plot",
    )
    parser.add_argument(
        "--export_csv",
        type=str,
        default="",
        help="Optional CSV path to store per-sample stats",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=-1,
        help="Optional cap on the number of samples to visualize",
    )
    parser.add_argument(
        "--figure_dpi",
        type=int,
        default=200,
        help="DPI for the saved figure",
    )

    args = parser.parse_args()
    args.is_training = 0

    _resolve_log_dir(args)
    _configure_device(args)

    exp = Exp_Long_Term_Forecast(args)
    stats = _collect_gate_stats(exp, mode="test", sample_limit=args.sample_limit)

    total = stats["indices"].size
    print(f"Collected statistics for {total} test samples")
    if np.isfinite(stats["difficulties"]).any():
        diff_min = np.nanmin(stats["difficulties"])
        diff_max = np.nanmax(stats["difficulties"])
        print(f"Difficulty range: [{diff_min:.4f}, {diff_max:.4f}]")
    gate_min = np.nanmin(stats["gates"])
    gate_max = np.nanmax(stats["gates"])
    print(f"Gate value range: [{gate_min:.4f}, {gate_max:.4f}]")
    mse_mean = float(np.mean(stats["mse"]))
    mae_mean = float(np.mean(stats["mae"]))
    print(f"Average per-sample MSE: {mse_mean:.6f}")
    print(f"Average per-sample MAE: {mae_mean:.6f}")

    if args.export_csv:
        _write_csv(args.export_csv, stats)
        print(f"Per-sample statistics saved to {args.export_csv}")

    analysis = _analyze_gate_behavior(stats)
    intersect_threshold = analysis.get("intersect") if analysis else None
    if intersect_threshold is not None:
        print(f"Intersection at difficulty: {intersect_threshold:.4f}")
    if analysis.get("overall_ratio") is not None:
        print(
            f"For gate=1 samples: {analysis['overall_ratio']:.3f} fraction have actual MAE < predicted MAE"
        )

    override_stats = None
    if intersect_threshold is not None:
        override_stats = _collect_gate_stats(
            exp,
            mode="test",
            sample_limit=args.sample_limit,
            gate_override_threshold=intersect_threshold,
        )
        override_mae = float(np.mean(override_stats["mae"])) if override_stats["mae"].size else float("nan")
        override_mse = float(np.mean(override_stats["mse"])) if override_stats["mse"].size else float("nan")
        print(
            "Override run (gate=0 for diff<{:.4f}) metrics: MSE={:.6f}, MAE={:.6f}".format(
                intersect_threshold,
                override_mse,
                override_mae,
            )
        )
    else:
        print("Unable to derive intersection threshold; skipping override test run")

    _plot_relationships(
        args.output_path,
        stats,
        analysis,
        override_stats,
        intersect_threshold,
        args.figure_dpi,
    )
    print(f"Figure saved to {args.output_path}")


if __name__ == "__main__":
    main()
