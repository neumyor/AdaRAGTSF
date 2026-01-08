#!/usr/bin/env python3
"""Train a linear regressor to predict relative improvement from history windows."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider


@dataclass
class ProviderArgs:
    """Lightweight container for the data provider configuration."""

    data: str
    root_path: str
    data_path: str
    features: str
    target: str
    freq: str
    seq_len: int
    label_len: int
    pred_len: int
    batch_size: int
    num_workers: int
    embed: str = "timeF"
    channel_limit: int = -1
    augmentation_ratio: float = 0.0


class ImprovementDataset(Dataset):
    """Wrap a base dataset while expanding channel dimension into the batch axis."""

    def __init__(self, base_dataset: Dataset, label_map: Dict[int, np.ndarray]):
        self.base_dataset = base_dataset
        self.label_map = label_map
        if len(base_dataset) == 0:
            raise ValueError("Base dataset is empty; cannot align improvement labels.")

        # Inspect a representative sample to infer (sequence length, channels)
        _, sample_seq, _, _, _ = self.base_dataset[0]
        sample_arr = np.asarray(sample_seq)
        if sample_arr.ndim == 1:
            self.seq_len = sample_arr.shape[0]
            self.num_channels = 1
        elif sample_arr.ndim == 2:
            self.seq_len, self.num_channels = sample_arr.shape
        else:
            raise ValueError("Expected history windows to be 1-D or 2-D arrays.")

        # Materialize (sample, channel, label) triplets so the dataloader can treat
        # each channel slice as an independent training example.
        self.entries: List[Tuple[int, int, float]] = []
        for base_idx, channel_values in label_map.items():
            if base_idx >= len(base_dataset):
                continue
            channel_vec = np.asarray(channel_values, dtype=np.float32).flatten()
            if channel_vec.size == 0:
                continue
            if channel_vec.size not in (1, self.num_channels):
                raise ValueError(
                    f"Sample {base_idx} label dimension {channel_vec.size} != dataset channels {self.num_channels}."
                )
            if channel_vec.size == 1 and self.num_channels > 1:
                channel_vec = np.repeat(channel_vec, self.num_channels)
            for ch in range(self.num_channels):
                self.entries.append((base_idx, ch, float(channel_vec[ch])))

        if not self.entries:
            raise ValueError("No overlapping sample/channel labels found for this dataset.")

    def __len__(self) -> int:  # noqa: D401
        return len(self.entries)

    def __getitem__(self, item: int):
        base_idx, channel_idx, target_val = self.entries[item]
        _, seq_x, _, _, _ = self.base_dataset[base_idx]
        seq_arr = np.asarray(seq_x)
        if seq_arr.ndim == 1:
            channel_series = seq_arr
        else:
            channel_series = seq_arr[:, channel_idx]
        features = torch.as_tensor(channel_series, dtype=torch.float32)
        target = torch.tensor(target_val, dtype=torch.float32)
        return features, target


class LinearPredictor(nn.Module):
    """Single linear layer that maps flattened history windows to improvement."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.regressor = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        batch = x.shape[0]
        flattened = x.view(batch, -1)
        return self.regressor(flattened).squeeze(-1)


class MultiScaleTemporalRegressor(nn.Module):
    """Temporal CNN with multi-scale receptive fields for richer pattern capture."""

    def __init__(
        self,
        hidden_dim: int,
        kernels: Sequence[int],
        dilations: Sequence[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(kernels) != len(dilations):
            raise ValueError("kernels and dilations must have the same length")
        self.branches = nn.ModuleList()
        for k, d in zip(kernels, dilations):
            if k % 2 == 0:
                raise ValueError("Kernel sizes must be odd to retain sequence length with 'same' padding.")
            padding = (k - 1) // 2 * d
            branch = nn.Sequential(
                nn.Conv1d(1, hidden_dim, kernel_size=k, dilation=d, padding=padding, bias=False),
                nn.GELU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.GELU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout),
            )
            self.branches.append(branch)
        self.readout = nn.Sequential(
            nn.LayerNorm(len(self.branches) * hidden_dim),
            nn.Linear(len(self.branches) * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len]
        x = x.unsqueeze(1)
        pooled = []
        for branch in self.branches:
            feat = branch(x)
            pooled.append(feat.mean(dim=-1))  # global average pooling over time
        merged = torch.cat(pooled, dim=1)
        return self.readout(merged).squeeze(-1)


class FeatureEngineeredClassifier(nn.Module):
    """Classifier built on handcrafted temporal statistics and spectral energy cues."""

    def __init__(self, seq_len: int, hidden_dim: int = 128, dropout: float = 0.1, short_window: int = 32) -> None:
        super().__init__()
        if short_window <= 0 or short_window > seq_len:
            raise ValueError("short_window must be within the sequence length.")
        self.seq_len = seq_len
        self.short_window = short_window
        self.register_buffer("time_index", torch.linspace(0.0, 1.0, steps=seq_len).unsqueeze(0))
        feature_dim = 16  # number of engineered summary statistics
        hidden_mid = max(hidden_dim // 2, 32)
        self.mlp = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_mid, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = seq
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False)
        min_v, _ = x.min(dim=1, keepdim=True)
        max_v, _ = x.max(dim=1, keepdim=True)
        value_range = max_v - min_v
        start = x[:, :1]
        end = x[:, -1:]
        delta = end - start
        short_mean = x[:, -self.short_window :].mean(dim=1, keepdim=True)
        mean_contrast = short_mean - mean
        time_centered = self.time_index - self.time_index.mean()
        slope = torch.sum(time_centered * x, dim=1, keepdim=True) / torch.sum(time_centered ** 2)
        diff = x[:, 1:] - x[:, :-1]
        diff_std = diff.std(dim=1, keepdim=True, unbiased=False)
        diff_abs_mean = diff.abs().mean(dim=1, keepdim=True)
        fft_vals = torch.fft.rfft(x, dim=1)
        power = torch.abs(fft_vals) ** 2
        cutoff = max(power.shape[1] // 4, 1)
        low_energy = power[:, :cutoff].mean(dim=1, keepdim=True)
        high_energy = power[:, cutoff:].mean(dim=1, keepdim=True) if cutoff < power.shape[1] else torch.zeros_like(low_energy)
        energy_ratio = low_energy / (high_energy + 1e-6)
        features = torch.cat(
            [
                mean,
                std,
                min_v,
                max_v,
                value_range,
                start,
                end,
                delta,
                short_mean,
                mean_contrast,
                slope,
                diff_std,
                diff_abs_mean,
                low_energy,
                high_energy,
                energy_ratio,
            ],
            dim=1,
        )
        return self.mlp(features).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_int_list(raw: str, fallback: Sequence[int]) -> List[int]:
    if not raw:
        return list(fallback)
    try:
        return [int(tok) for tok in raw.split(',') if tok]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Cannot parse integer list from '{raw}'") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train linear improvement predictor.")
    parser.add_argument("--improvement-path", required=True, help="JSONL file with relative_improvement labels.")
    parser.add_argument("--data", default="electricity", help="Dataset key for data_provider (e.g., electricity, ETTh1).")
    parser.add_argument("--root-path", default="./data/electricity", help="Root directory containing the data file.")
    parser.add_argument("--data-path", default="electricity.csv", help="CSV file relative to root path.")
    parser.add_argument("--features", default="M", choices=["S", "M", "MS"], help="Feature setting passed to dataset.")
    parser.add_argument("--target", default="OT", help="Target column in the dataset.")
    parser.add_argument("--freq", default="h", help="Sampling frequency string used by time encoding.")
    parser.add_argument("--embed", default="timeF", help="Embedding flag consumed by data_provider.")
    parser.add_argument("--channel-limit", type=int, default=-1, help="Optional cap on the number of feature channels.")
    parser.add_argument("--seq-len", type=int, default=96, help="Encoder sequence length.")
    parser.add_argument("--label-len", type=int, default=48, help="Decoder warmup length (unused but required by dataset).")
    parser.add_argument("--pred-len", type=int, default=24, help="Decoder prediction horizon.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for both data provider and trainer.")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader worker count.")
    parser.add_argument("--train-splits", nargs="*", default=["train"], help="Splits used for training.")
    parser.add_argument("--val-splits", nargs="*", default=["val"], help="Splits used for validation.")
    parser.add_argument("--test-splits", nargs="*", default=["test"], help="Splits evaluated after training.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay.")
    parser.add_argument("--grad-clip", type=float, default=0.0, help="Optional gradient clipping value (0 disables).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device identifier (cpu or cuda:0).")
    parser.add_argument("--checkpoint-path", default="", help="Where to store the best model state (optional).")
    parser.add_argument("--resume-path", default="", help="Checkpoint to resume from (loads model and optimizer states).")
    parser.add_argument("--log-interval", type=int, default=1000, help="Mini-batch logging interval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--model-type",
        choices=["linear", "multiscale", "engineered"],
        default="linear",
        help="Architecture variant to use.",
    )
    parser.add_argument("--ms-hidden-dim", type=int, default=128, help="Hidden dim per multi-scale branch.")
    parser.add_argument(
        "--ms-kernels",
        type=str,
        default="3,9,27",
        help="Comma-separated odd kernel sizes for multi-scale branches.",
    )
    parser.add_argument(
        "--ms-dilations",
        type=str,
        default="1,2,3",
        help="Comma-separated dilation factors for multi-scale branches.",
    )
    parser.add_argument("--ms-dropout", type=float, default=0.1, help="Dropout probability inside the multi-scale model.")
    parser.add_argument("--eng-hidden-dim", type=int, default=128, help="Hidden size for engineered-feature classifier.")
    parser.add_argument("--eng-dropout", type=float, default=0.1, help="Dropout rate for engineered-feature classifier.")
    parser.add_argument("--eng-short-window", type=int, default=32, help="Tail window length for engineered short-term stats.")
    return parser.parse_args()


def load_improvement_labels(path: str, splits: Iterable[str]) -> Dict[str, Dict[int, np.ndarray]]:
    required = set(splits)
    labels: Dict[str, Dict[int, np.ndarray]] = {split: {} for split in required}
    with open(path, "r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                preview = raw_line.strip()
                print(f"[WARN] 跳过无法解析的行 \n#{line_number}): {exc} :: {preview}")
                continue
            split = record["split"]
            if required and split not in required:
                continue
            sample_idx = int(record["sample_idx"])
            # Prefer channel-level labels, but gracefully fall back to scalar ones
            # produced by older exporters so the script stays backward compatible.
            if "channel_relative_improvement" in record:
                rel_values = np.asarray(record["channel_relative_improvement"], dtype=np.float32)
            elif "relative_improvement" in record:
                rel_values = np.asarray([record["relative_improvement"]], dtype=np.float32)
            else:
                continue
            labels.setdefault(split, {})[sample_idx] = rel_values
    return labels


def summarize_label_distribution(labels: Dict[str, Dict[int, np.ndarray]], splits: Iterable[str]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for split in splits:
        label_map = labels.get(split)
        if not label_map:
            summary[split] = {
                "total": 0.0,
                "positive": 0.0,
                "negative": 0.0,
                "positive_ratio": float("nan"),
                "negative_ratio": float("nan"),
            }
            continue
        pos = 0.0
        neg = 0.0
        for arr in label_map.values():
            vec = np.asarray(arr, dtype=np.float32)
            pos += float(np.sum(vec >= 0.5))
            neg += float(np.sum(vec < 0.5))
        total = pos + neg
        summary[split] = {
            "total": total,
            "positive": pos,
            "negative": neg,
            "positive_ratio": (pos / total) if total > 0 else float("nan"),
            "negative_ratio": (neg / total) if total > 0 else float("nan"),
        }
    return summary


def build_split_dataset(split: str, provider_args: ProviderArgs, labels: Dict[str, Dict[int, np.ndarray]]) -> Optional[Dataset]:
    label_map = labels.get(split, {})
    if not label_map:
        print(f"[WARN] Split '{split}' missing improvement labels; skipping.")
        return None
    dataset, _ = data_provider(provider_args, split)
    try:
        return ImprovementDataset(dataset, label_map)
    except ValueError as exc:
        print(f"[WARN] Split '{split}' has zero matched samples: {exc}")
        return None


def concat_if_needed(datasets: Sequence[Optional[Dataset]]) -> Optional[Dataset]:
    materialized = [ds for ds in datasets if ds is not None]
    if not materialized:
        return None
    if len(materialized) == 1:
        return materialized[0]
    return ConcatDataset(materialized)


def init_model(train_dataset: Dataset, device: torch.device, args: argparse.Namespace) -> nn.Module:
    sample_features, _ = train_dataset[0]
    input_dim = int(sample_features.numel())
    if args.model_type == "linear":
        model: nn.Module = LinearPredictor(input_dim=input_dim)
    elif args.model_type == "multiscale":
        seq_len = int(sample_features.shape[-1])
        kernels = _parse_int_list(args.ms_kernels, [3, 9, 27])
        dilations = _parse_int_list(args.ms_dilations, [1, 2, 3])
        model = MultiScaleTemporalRegressor(
            hidden_dim=args.ms_hidden_dim,
            kernels=kernels,
            dilations=dilations,
            dropout=args.ms_dropout,
        )
    else:
        seq_len = int(sample_features.shape[-1])
        model = FeatureEngineeredClassifier(
            seq_len=seq_len,
            hidden_dim=args.eng_hidden_dim,
            dropout=args.eng_dropout,
            short_window=args.eng_short_window,
        )
    return model.to(device)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 0.0,
    log_interval: int = 1000,
    stage: str = "train",
) -> Tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    correct = 0
    for step, (seq, target) in enumerate(loader, start=1):
        # Each seq is already a single-channel history vector thanks to ImprovementDataset
        seq = seq.to(device)
        target = target.to(device)
        # 将seq归一化为均值为1方差为0的序列
        seq = (seq - seq.mean(dim=1, keepdim=True)) / (seq.std(dim=1, keepdim=True) + 1e-6)
        logits = model(seq)
        loss = criterion(logits, target)
        if training:
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += torch.sum(preds == target).item()
            total_loss += loss.item() * seq.size(0)
            total_count += seq.size(0)
        if training and step % log_interval == 0:
            print(f"[{stage}] step={step} loss={loss.item():.6f}")
    avg_loss = total_loss / max(total_count, 1)
    accuracy = correct / max(total_count, 1)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Dict[str, float]:
    if loader is None:
        return {"loss": float("nan"), "acc": float("nan")}
    model.eval()
    loss_total = 0.0
    count = 0
    correct = 0
    for seq, target in loader:
        seq = seq.to(device)
        target = target.to(device)
        logits = model(seq)
        loss = criterion(logits, target)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        correct += torch.sum(preds == target).item()
        loss_total += loss.item() * seq.size(0)
        count += seq.size(0)
    if count == 0:
        return {"loss": float("nan"), "acc": float("nan")}
    return {"loss": loss_total / count, "acc": correct / count}


def save_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_metric: float) -> None:
    if not path:
        return
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
    }
    tmp_path = Path(path).with_suffix(".tmp")
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)
    print(f"[INFO] Saved checkpoint to {path}")


def resume_if_needed(path: str, model: nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    if not path or not os.path.isfile(path):
        return {"epoch": 0, "best_metric": float("inf")}
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt.get("optimizer_state", {}))
    epoch = int(ckpt.get("epoch", 0))
    best_metric = float(ckpt.get("best_metric", float("inf")))
    print(f"[INFO] Resumed from {path} at epoch {epoch}")
    return {"epoch": epoch, "best_metric": best_metric}


def build_loader(dataset: Optional[Dataset], batch_size: int, num_workers: int, shuffle: bool, device: torch.device) -> Optional[DataLoader]:
    if dataset is None:
        return None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    requested_splits: List[str] = list(dict.fromkeys(args.train_splits + args.val_splits + args.test_splits))
    label_sets = load_improvement_labels(args.improvement_path, requested_splits)
    label_summary = summarize_label_distribution(label_sets, requested_splits)
    for split in requested_splits:
        stats = label_summary.get(split)
        if not stats:
            continue
        total = int(stats["total"]) if np.isfinite(stats["total"]) else 0
        pos = int(stats["positive"]) if np.isfinite(stats["positive"]) else 0
        neg = int(stats["negative"]) if np.isfinite(stats["negative"]) else 0
        pos_ratio = stats["positive_ratio"]
        neg_ratio = stats["negative_ratio"]
        print(
            f"[LabelStats] split={split} total={total} pos={pos} neg={neg} "
            f"pos_ratio={pos_ratio:.4f} neg_ratio={neg_ratio:.4f}"
        )

    provider_args = ProviderArgs(
        data=args.data,
        root_path=args.root_path,
        data_path=args.data_path,
        features=args.features,
        target=args.target,
        freq=args.freq,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        embed=args.embed,
        channel_limit=args.channel_limit,
    )

    train_dataset = concat_if_needed([build_split_dataset(split, provider_args, label_sets) for split in args.train_splits])
    if train_dataset is None:
        raise RuntimeError("No training data available. Check improvement labels and splits.")
    val_dataset = concat_if_needed([build_split_dataset(split, provider_args, label_sets) for split in args.val_splits])
    test_datasets = {
        split: build_split_dataset(split, provider_args, label_sets)
        for split in args.test_splits
    }

    train_loader = build_loader(train_dataset, args.batch_size, args.num_workers, True, device)
    val_loader = build_loader(val_dataset, args.batch_size, args.num_workers, False, device)
    test_loaders = {
        split: build_loader(ds, args.batch_size, args.num_workers, False, device)
        for split, ds in test_datasets.items()
        if ds is not None
    }

    model = init_model(train_dataset, device, args)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    checkpoint_meta = resume_if_needed(args.resume_path, model, optimizer)
    start_epoch = checkpoint_meta.get("epoch", 0)
    best_val = checkpoint_meta.get("best_metric", float("inf"))

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            log_interval=args.log_interval,
            stage=f"epoch-{epoch}",
        )
        log_msg = f"Epoch {epoch}/{args.epochs} :: train_bce={train_loss:.6f}, train_acc={train_acc:.4f}"
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device, criterion)
            log_msg += f", val_bce={val_metrics['loss']:.6f}, val_acc={val_metrics['acc']:.4f}"
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                save_checkpoint(args.checkpoint_path, model, optimizer, epoch, best_val)
        else:
            save_checkpoint(args.checkpoint_path, model, optimizer, epoch, best_val)
        print(log_msg)

    print("Training finished. Evaluating test splits...")
    if args.checkpoint_path and os.path.isfile(args.checkpoint_path):
        ckpt = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[INFO] Loaded best checkpoint from {args.checkpoint_path}")

    for split, loader in test_loaders.items():
        if loader is None:
            print(f"[WARN] Test split '{split}' had no data; skipping.")
            continue
        metrics = evaluate(model, loader, device, criterion)
        print(f"[TEST] split={split} bce={metrics['loss']:.6f} acc={metrics['acc']:.4f}")


if __name__ == "__main__":
    main()
