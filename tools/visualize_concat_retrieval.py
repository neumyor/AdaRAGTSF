#!/usr/bin/env python3
"""Visualize ConcatRetrievalRA predictions and retrieved neighbors on test samples."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from easydict import EasyDict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.data_factory import data_provider
from models.ConcatRetrievalRA import Model as ConcatRetrievalRA

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ConcatRetrievalRA visualization helper")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to ConcatRetrievalRA checkpoint containing init_args and state_dict",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "logs" / "concat_retrieval_viz"),
        help="Directory to store generated figures",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
        help="Dataset split to sample from (default: test)",
    )
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        default=None,
        help="Explicit sample indices within the chosen split",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of samples to draw when --sample-indices is not provided",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel id to visualize (0-indexed)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on, e.g. cpu, cuda:0, auto",
    )
    parser.add_argument(
        "--denormalize",
        action="store_true",
        help="Inverse the StandardScaler to plot in original value space",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Figure DPI",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used when sampling indices",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_checkpoint(ckpt_path: str, map_location: torch.device) -> Dict:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=map_location)
    required = {"model_name", "init_args", "state_dict"}
    if not required.issubset(ckpt.keys()):
        missing = required - set(ckpt.keys())
        raise ValueError(f"Checkpoint missing keys: {missing}")
    if ckpt["model_name"] != "ConcatRetrievalRA":
        raise ValueError(f"Checkpoint model mismatch: {ckpt['model_name']}")
    return ckpt


def make_args_namespace(init_args: Dict, device: torch.device) -> SimpleNamespace:
    merged = dict(init_args)
    merged["is_training"] = 0
    merged["device"] = str(device)
    merged["use_gpu"] = device.type == "cuda"
    return SimpleNamespace(**merged)


def instantiate_model(init_args: Dict, state_dict: Dict, device: torch.device) -> ConcatRetrievalRA:
    configs = EasyDict(init_args)
    configs.device = str(device)
    configs.use_gpu = device.type == "cuda"
    model = ConcatRetrievalRA(configs).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def build_datasets(args_ns: SimpleNamespace):
    train_data, _ = data_provider(args_ns, "train")
    valid_data, _ = data_provider(args_ns, "val")
    test_data, _ = data_provider(args_ns, "test")
    return train_data, valid_data, test_data


def pick_indices(split_len: int, requested: Sequence[int] | None, k: int, seed: int) -> List[int]:
    if requested:
        valid = []
        for idx in requested:
            if 0 <= idx < split_len:
                valid.append(int(idx))
            else:
                print(f"Skipping out-of-range index {idx} (0..{split_len-1})")
        if not valid:
            raise ValueError("No valid sample indices provided")
        return sorted(set(valid))
    rng = np.random.default_rng(seed)
    k = min(max(k, 1), split_len)
    return sorted(rng.choice(split_len, size=k, replace=False).tolist())


def maybe_denormalize(dataset, array: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return array
    shape = array.shape
    flat = array.reshape(-1, shape[-1])
    restored = dataset.inverse_transform(flat)
    return restored.reshape(shape)


def collect_neighbor(model: ConcatRetrievalRA, split: str, sample_idx: int, channel: int):
    nn_store = model.retrieval_dict[split]["nn_time_idx"]
    if channel >= nn_store.shape[0]:
        raise ValueError(f"Channel {channel} out of range for retrieval tensor shape {nn_store.shape}")
    nn_idx = int(nn_store[channel, sample_idx, 0])
    if nn_idx < 0:
        raise RuntimeError(f"Sample {sample_idx} channel {channel} has no retrieved neighbor")
    train_vals = model.kb_dict["train"]["values"].cpu()
    train_futs = model.kb_dict["train"]["futures"].cpu()
    hist = train_vals[nn_idx].numpy()
    fut = train_futs[nn_idx].numpy()
    time_pairs = model.kb_dict["train"].get("time_pairs", [])
    pair = time_pairs[nn_idx] if nn_idx < len(time_pairs) else None
    return nn_idx, hist, fut, pair


def visualize_sample(
    *,
    model: ConcatRetrievalRA,
    datasets: Dict[str, object],
    split: str,
    sample_idx: int,
    channel: int,
    device: torch.device,
    output_dir: Path,
    denormalize: bool,
    dpi: int,
):
    split_dataset = datasets[split]
    _, seq_x, seq_y, _, _ = split_dataset[sample_idx]
    seq_x = np.asarray(seq_x, dtype=np.float32)
    seq_y = np.asarray(seq_y, dtype=np.float32)
    seq_len = seq_x.shape[0]
    pred_len = model.pred_len

    # Model prediction
    batch_x = torch.from_numpy(seq_x).unsqueeze(0).to(device)
    batch_idx = torch.tensor([sample_idx], dtype=torch.long, device=device)
    with torch.no_grad():
        y_hat = model.forecast(batch_x, batch_idx, mode=split)
    pred_full = y_hat.squeeze(0).detach().cpu().numpy()
    true_full = seq_y[-pred_len:, :]
    hist_full = seq_x

    hist_full = maybe_denormalize(split_dataset, hist_full, denormalize)
    true_full = maybe_denormalize(split_dataset, true_full, denormalize)
    pred_full = maybe_denormalize(split_dataset, pred_full, denormalize)

    curr_hist = hist_full[:, channel]
    true_future = true_full[:, channel]
    pred_future = pred_full[:, channel]
    residual = pred_future - true_future

    # Retrieved neighbor
    nn_idx, nbr_hist_full, nbr_fut_full, time_pair = collect_neighbor(model, split, sample_idx, channel)
    nbr_hist_full = maybe_denormalize(datasets["train"], nbr_hist_full, denormalize)
    nbr_fut_full = maybe_denormalize(datasets["train"], nbr_fut_full, denormalize)
    nbr_hist = nbr_hist_full[:, channel]
    nbr_future = nbr_fut_full[:, channel]

    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=False)
    fig.suptitle(
        f"Sample {split}:{sample_idx} | Channel {channel} | Neighbor {nn_idx} | MAE {mae:.3f} RMSE {rmse:.3f}",
        fontsize=13,
    )

    axes[0].plot(np.arange(seq_len), curr_hist, label="Current history", linewidth=1.4)
    axes[0].plot(np.arange(seq_len), nbr_hist, label="Neighbor history", linewidth=1.2, alpha=0.8)
    axes[0].set_ylabel("Value")
    axes[0].set_title("History comparison")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    neighbor_concat = np.concatenate([nbr_hist, nbr_future])
    axes[1].plot(np.arange(neighbor_concat.shape[0]), neighbor_concat, label="Neighbor hist+future", linewidth=1.2)
    axes[1].axvline(seq_len - 0.5, color="k", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Neighbor")
    axes[1].set_title("Retrieved neighbor window")
    axes[1].grid(alpha=0.3)

    axes[2].plot(np.arange(pred_len), true_future, label="Ground truth", linewidth=1.4)
    axes[2].plot(np.arange(pred_len), pred_future, label="Prediction", linewidth=1.2)
    axes[2].set_ylabel("Forecast")
    axes[2].set_title("Prediction vs truth")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    axes[3].bar(np.arange(pred_len), residual, width=0.8, color="#d95f02", alpha=0.8)
    axes[3].axhline(0.0, color="black", linewidth=0.8)
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Forecast horizon (steps)")
    axes[3].grid(alpha=0.3)

    meta_text = f"Neighbor window: {time_pair}" if time_pair else "Neighbor window: N/A"
    axes[1].text(0.01, 0.92, meta_text, transform=axes[1].transAxes, fontsize=10, bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"))

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / f"sample_{split}_{sample_idx}_ch{channel}.png"
    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved visualization -> {fig_path} | MAE={mae:.4f} RMSE={rmse:.4f} neighbor={nn_idx}")


def main():
    args = parse_args()
    device = resolve_device(args.device)

    ckpt = load_checkpoint(args.checkpoint, device)
    args_ns = make_args_namespace(ckpt["init_args"], device)
    model = instantiate_model(ckpt["init_args"], ckpt["state_dict"], device)

    train_data, valid_data, test_data = build_datasets(args_ns)
    datasets = {"train": train_data, "valid": valid_data, "test": test_data}
    model.prepare_dataset(train_data, valid_data, test_data)

    if args.channel >= ckpt["init_args"].get("enc_in", 1):
        raise ValueError(f"Channel {args.channel} out of range (enc_in={ckpt['init_args'].get('enc_in')})")

    split_dataset = datasets[args.split]
    sample_indices = pick_indices(len(split_dataset), args.sample_indices, args.num_samples, args.seed)

    for sample_idx in sample_indices:
        visualize_sample(
            model=model,
            datasets=datasets,
            split=args.split,
            sample_idx=sample_idx,
            channel=args.channel,
            device=device,
            output_dir=Path(args.output_dir),
            denormalize=args.denormalize,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
