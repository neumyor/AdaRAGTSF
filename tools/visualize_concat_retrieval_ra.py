#!/usr/bin/env python3
"""Visual diagnostics for ConcatRetrievalRA on the test split.

This script loads a trained ConcatRetrievalRA checkpoint, replays the test dataloader,
computes per-sample errors, highlights the best/worst examples, and generates visualizations
that overlay:
    * current history vs. retrieved neighbor history
    * ground-truth future vs. model prediction vs. neighbor future
    * absolute prediction error curves
Alongside textual summaries (sample id, error metrics, neighbor indices, normalization mode).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from torch.utils.data import DataLoader

from data_provider.data_factory import data_provider
from models.ConcatRetrievalRA import Model as ConcatRetrievalRA


def _auto_device(request: str) -> torch.device:
    if request and request != "auto":
        return torch.device(request)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_checkpoint(ckpt_path: str) -> Tuple[Dict, Dict]:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if "init_args" not in checkpoint or "state_dict" not in checkpoint:
        raise RuntimeError("Checkpoint missing 'init_args' or 'state_dict'")
    return checkpoint["init_args"], checkpoint["state_dict"]


def _build_namespace(init_args: Dict, overrides: Dict) -> argparse.Namespace:
    merged = dict(init_args)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    ns = argparse.Namespace(**merged)
    if not hasattr(ns, "num_workers"):
        ns.num_workers = 2
    if not hasattr(ns, "batch_size"):
        ns.batch_size = 32
    if not hasattr(ns, "features"):
        ns.features = "M"
    if not hasattr(ns, "task_name"):
        ns.task_name = "long_term_forecast"
    if not hasattr(ns, "concat_norm_mode"):
        ns.concat_norm_mode = "none"
    ns.is_training = 0
    ns.use_gpu = torch.cuda.is_available()
    return ns


@dataclass
class SampleMetric:
    sample_idx: int
    mse: float
    mae: float


@dataclass
class SampleDetail:
    sample_idx: int
    mse: float
    mae: float
    history: np.ndarray  # (seq_len, enc_in)
    true_future: np.ndarray  # (pred_len, c_out)
    pred_future: np.ndarray  # (pred_len, c_out)
    neighbors: List[Dict]


def _gather_neighbors(
    model: ConcatRetrievalRA,
    sample_idx: int,
    channel: int,
    topk: int,
) -> List[Dict]:
    retr_store = model.retrieval_dict.get("test", {}).get("nn_time_idx")
    if retr_store is None:
        return []
    channels = retr_store.shape[0]
    channel = max(0, min(channel, channels - 1))
    topk = max(1, min(topk, retr_store.shape[-1]))
    neighbor_ids = retr_store[channel, sample_idx, :topk]
    neighbor_ids = neighbor_ids[neighbor_ids >= 0]
    if len(neighbor_ids) == 0:
        return []
    values = model.kb_dict["train"]["values"][:, :, channel].cpu()
    futures = model.kb_dict["train"]["futures"][:, :, channel].cpu()
    neighbors: List[Dict] = []
    for rank, nid in enumerate(neighbor_ids.tolist(), start=1):
        neighbors.append(
            {
                "rank": rank,
                "index": int(nid),
                "history": values[nid].numpy(),
                "future": futures[nid].numpy(),
            }
        )
    return neighbors


def _plot_sample(
    detail: SampleDetail,
    channel: int,
    concat_norm_mode: str,
    exp_tag: str,
    out_path: str,
) -> None:
    hist = detail.history[:, min(channel, detail.history.shape[1] - 1)]
    true_fut = detail.true_future[:, min(channel, detail.true_future.shape[1] - 1)]
    pred_fut = detail.pred_future[:, min(channel, detail.pred_future.shape[1] - 1)]
    abs_err = np.abs(pred_fut - true_fut)
    neighbors = detail.neighbors

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(hist, label="Current History", color="tab:blue", linewidth=2)
    for nbr in neighbors[:3]:
        axes[0, 0].plot(
            nbr["history"],
            linestyle="--",
            alpha=0.7,
            label=f"Nbr#{nbr['rank']} (idx={nbr['index']})",
        )
    axes[0, 0].set_title("History vs. Retrieved Histories")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Value")
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(true_fut, label="Ground Truth", color="tab:green", linewidth=2)
    axes[0, 1].plot(pred_fut, label="Prediction", color="tab:red", linestyle="-.", linewidth=2)
    for nbr in neighbors[:3]:
        axes[0, 1].plot(
            nbr["future"],
            linestyle=":",
            alpha=0.7,
            label=f"Nbr Future #{nbr['rank']}",
        )
    axes[0, 1].set_title("Future Trajectories")
    axes[0, 1].set_xlabel("Forecast Horizon")
    axes[0, 1].set_ylabel("Value")
    axes[0, 1].legend(loc="upper right")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(abs_err, color="tab:purple", linewidth=2)
    axes[1, 0].set_title("Absolute Error (|prediction - truth|)")
    axes[1, 0].set_xlabel("Forecast Horizon")
    axes[1, 0].set_ylabel("Absolute Error")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].axis("off")
    neighbor_text = "\n".join(
        [
            f"Nbr#{nbr['rank']}: idx={nbr['index']}"
            for nbr in neighbors[:5]
        ]
    ) or "No valid neighbors"
    summary_lines = [
        f"Experiment: {exp_tag}",
        f"Sample idx: {detail.sample_idx}",
        f"Normalization: {concat_norm_mode}",
        f"MSE: {detail.mse:.4f}",
        f"MAE: {detail.mae:.4f}",
        "Neighbors:",
        neighbor_text,
    ]
    axes[1, 1].text(0.02, 0.98, "\n".join(summary_lines), va="top", ha="left", fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate(
    model: ConcatRetrievalRA,
    loader: DataLoader,
    device: torch.device,
    features: str,
    pred_len: int,
    max_batches: int,
) -> Tuple[List[SampleMetric], int]:
    metrics: List[SampleMetric] = []
    batches = 0
    f_dim = -1 if features == "MS" else 0
    with torch.no_grad():
        for batch in loader:
            if max_batches and batches >= max_batches:
                break
            index, batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            outputs = model(batch_x, index, mode="test")
            outputs = outputs[:, -pred_len:, f_dim:]
            target = batch_y[:, -pred_len:, f_dim:]
            mse = torch.mean((outputs - target) ** 2, dim=(1, 2))
            mae = torch.mean(torch.abs(outputs - target), dim=(1, 2))
            for i in range(batch_x.size(0)):
                metrics.append(
                    SampleMetric(
                        sample_idx=int(index[i].item()),
                        mse=float(mse[i].item()),
                        mae=float(mae[i].item()),
                    )
                )
            batches += 1
    return metrics, batches


def _collect_details(
    model: ConcatRetrievalRA,
    loader: DataLoader,
    device: torch.device,
    target_indices: Sequence[int],
    features: str,
    pred_len: int,
    channel: int,
    topk_neighbors: int,
    max_batches: int,
) -> Dict[int, SampleDetail]:
    target_set = set(target_indices)
    details: Dict[int, SampleDetail] = {}
    f_dim = -1 if features == "MS" else 0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            if max_batches and batches >= max_batches:
                break
            if len(details) == len(target_set):
                break
            index, batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            outputs = model(batch_x, index, mode="test")
            outputs = outputs[:, -pred_len:, f_dim:]
            target = batch_y[:, -pred_len:, f_dim:]
            mse = torch.mean((outputs - target) ** 2, dim=(1, 2))
            mae = torch.mean(torch.abs(outputs - target), dim=(1, 2))
            for i in range(batch_x.size(0)):
                sample_idx = int(index[i].item())
                if sample_idx not in target_set or sample_idx in details:
                    continue
                neighbors = _gather_neighbors(model, sample_idx, channel, topk_neighbors)
                details[sample_idx] = SampleDetail(
                    sample_idx=sample_idx,
                    mse=float(mse[i].item()),
                    mae=float(mae[i].item()),
                    history=batch_x[i].detach().cpu().numpy(),
                    true_future=target[i].detach().cpu().numpy(),
                    pred_future=outputs[i].detach().cpu().numpy(),
                    neighbors=neighbors,
                )
                if len(details) == len(target_set):
                    break
            batches += 1
    return details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize ConcatRetrievalRA diagnostics")
    parser.add_argument("--setting", type=str, default="", help="Experiment setting name under log_root")
    parser.add_argument("--exp_dir", type=str, default="", help="Override experiment directory path")
    parser.add_argument("--log_root", type=str, default="./logs", help="Base log directory")
    parser.add_argument("--checkpoint", type=str, default="", help="Direct checkpoint path override")
    parser.add_argument("--device", type=str, default="auto", help="Device (e.g. cuda:0, cpu, auto)")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="Batch size for evaluation passes")
    parser.add_argument("--channel", type=int, default=0, help="Channel index for visualization")
    parser.add_argument("--num_best", type=int, default=8, help="Number of best samples to visualize")
    parser.add_argument("--num_worst", type=int, default=8, help="Number of worst samples to visualize")
    parser.add_argument("--topk_neighbors", type=int, default=1, help="How many retrieved neighbors to visualize")
    parser.add_argument("--output_dir", type=str, default="./logs/concat_ra_viz", help="Output directory")
    parser.add_argument("--max_batches", type=int, default=0, help="Limit number of test batches to scan (0 = all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.exp_dir and not args.setting:
        raise SystemExit("Provide either --exp_dir or --setting")
    exp_dir = args.exp_dir or os.path.join(args.log_root, args.setting)
    ckpt_path = args.checkpoint or os.path.join(exp_dir, "checkpoints", "checkpoint.pth")
    init_args, state_dict = _load_checkpoint(ckpt_path)

    device = _auto_device(args.device)
    overrides = {
        "batch_size": args.eval_batch_size,
        "log_root": args.log_root,
        "device": str(device),
    }
    configs = _build_namespace(init_args, overrides)
    configs.batch_size = args.eval_batch_size or getattr(configs, "batch_size", 8)
    configs.device = str(device)
    configs.use_gpu = device.type == "cuda"
    configs.gpu = 0 if device.type == "cuda" else None

    print(f"Loaded checkpoint from {ckpt_path}")
    print(f"Using device: {device}")

    train_data, _ = data_provider(configs, "train")
    vali_data, _ = data_provider(configs, "val")
    test_data, _ = data_provider(configs, "test")
    test_loader = DataLoader(
        test_data,
        batch_size=configs.batch_size,
        shuffle=False,
        num_workers=configs.num_workers,
        drop_last=False,
    )

    model = ConcatRetrievalRA(configs)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    model.prepare_dataset(train_data, vali_data, test_data)

    metrics, batches_seen = _evaluate(
        model,
        test_loader,
        device,
        configs.features,
        configs.pred_len,
        args.max_batches,
    )
    if not metrics:
        raise RuntimeError("No samples processed; check dataloader or max_batches")

    metrics_sorted = sorted(metrics, key=lambda m: m.mse)
    num_best = min(args.num_best, len(metrics_sorted))
    num_worst = min(args.num_worst, len(metrics_sorted))
    best_samples = metrics_sorted[:num_best]
    worst_samples = metrics_sorted[-num_worst:][::-1]
    target_indices = [m.sample_idx for m in best_samples + worst_samples]

    # Rebuild loader for detail collection (fresh iterator)
    test_loader = DataLoader(
        test_data,
        batch_size=configs.batch_size,
        shuffle=False,
        num_workers=configs.num_workers,
        drop_last=False,
    )
    details = _collect_details(
        model,
        test_loader,
        device,
        target_indices,
        configs.features,
        configs.pred_len,
        args.channel,
        args.topk_neighbors,
        args.max_batches,
    )

    _ensure_dir(args.output_dir)
    summary_path = os.path.join(args.output_dir, "concat_ra_summary.json")
    csv_path = os.path.join(args.output_dir, "concat_ra_summary.csv")

    summary_payload = {
        "exp_dir": exp_dir,
        "checkpoint": ckpt_path,
        "concat_norm_mode": getattr(configs, "concat_norm_mode", "unknown"),
        "channel": args.channel,
        "num_samples_scanned": len(metrics_sorted),
        "num_batches_scanned": batches_seen,
        "best_samples": [m.__dict__ for m in best_samples],
        "worst_samples": [m.__dict__ for m in worst_samples],
    }
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary_payload, fp, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["rank", "kind", "sample_idx", "mse", "mae"])
        for rank, item in enumerate(worst_samples, start=1):
            writer.writerow([rank, "worst", item.sample_idx, f"{item.mse:.6f}", f"{item.mae:.6f}"])
        for rank, item in enumerate(best_samples, start=1):
            writer.writerow([rank, "best", item.sample_idx, f"{item.mse:.6f}", f"{item.mae:.6f}"])

    exp_tag = os.path.basename(exp_dir.rstrip("/")) or "exp"
    for kind, collection in (("worst", worst_samples), ("best", best_samples)):
        for rank, item in enumerate(collection, start=1):
            detail = details.get(item.sample_idx)
            if detail is None:
                print(f"[WARN] Missing detail for sample {item.sample_idx}, skipping plot")
                continue
            out_file = os.path.join(
                args.output_dir,
                f"{kind}_{rank:02d}_idx{item.sample_idx}.png",
            )
            _plot_sample(
                detail,
                args.channel,
                getattr(configs, "concat_norm_mode", "unknown"),
                exp_tag,
                out_file,
            )
            print(f"Saved {kind} sample visualization -> {out_file}")

    print(f"Summary JSON saved to {summary_path}")
    print(f"Summary CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
