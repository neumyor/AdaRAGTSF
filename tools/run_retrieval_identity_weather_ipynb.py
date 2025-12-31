"""Demo script: RetrievalBuilder v2 over weather data with configurable embeddings."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import torch
from easydict import EasyDict as edict

from data_provider.data_factory import data_provider
from retrieval.retrieval_builder_v2 import RetrievalBuilder


DEFAULT_NOTEBOOK_ARGS: Dict[str, Any] = {
    "signature": "weather_identity_demo",
    "cache_dir": "./cache/retrieval",
    "topk": 5,
    "kb_stride": 4,
    "batch_size": 16,
    "num_workers": 4,
    "sample_idx": 0,
    "channel_idx": 0,
    "inspect_topk": 3,
    "model_type": "full_sequence",
    "tail_steps": 32,
    "subset_steps": "",
    "plot_dir": "./analysis_plots_weather/retrieval_demo",
}


def build_weather_args(batch_size: int, num_workers: int) -> edict:
    """Construct the EasyDict config consumed by data_provider for weather data."""

    return edict(
        {
            "data": "custom",
            "root_path": "./data/weather/",
            "data_path": "weather.csv",
            "features": "M",
            "target": "OT",
            "freq": "h",
            "batch_size": batch_size,
            "augmentation_ratio": 0.0,
            "num_workers": num_workers,
            "log_root": "./logs/PhaseFormerRun",
            "inverse": False,
            "enc_in": 21,
            "dec_in": 21,
            "c_out": 21,
            "seq_len": 192,
            "label_len": 48,
            "pred_len": 96,
        }
    )


def build_builder_config(signature: str,
                         cache_dir: str,
                         topk: int,
                         kb_stride: int,
                         data_args: edict,
                         embedding_model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate CLI flags + dataset metadata into RetrievalBuilder kwargs."""

    return {
        "seq_len": int(data_args.seq_len),
        "pred_len": int(data_args.pred_len),
        "channels": int(data_args.enc_in),
        "signature": signature,
        "cache_dir": cache_dir,
        "topk": int(topk),
        "kb_stride": int(kb_stride),
        "retrieval_target": "values",
        "normalize_embeddings": False,
        "embedding_model": embedding_model_cfg,
    }


def load_datasets(data_args: edict):
    """Instantiate train/val/test datasets using the shared data provider."""

    train_set, _ = data_provider(data_args, "train")
    val_set, _ = data_provider(data_args, "val")
    test_set, _ = data_provider(data_args, "test")
    return train_set, val_set, test_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RetrievalBuilder v2 weather demo")
    parser.add_argument("--signature", default="weather_identity_demo", help="Cache signature identifier")
    parser.add_argument("--cache-dir", default="./cache/retrieval", help="Directory to persist retrieval caches")
    parser.add_argument("--topk", type=int, default=5, help="Number of neighbors to retrieve")
    parser.add_argument("--kb-stride", type=int, default=4, help="Stride used to subsample the train corpus")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for loading weather data")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--sample-idx", type=int, default=0, help="Test sample index to inspect after building")
    parser.add_argument("--channel-idx", type=int, default=0, help="Channel index to inspect after building")
    parser.add_argument("--inspect-topk", type=int, default=3, help="Neighbor count for inspection output")
    parser.add_argument(
        "--model-type",
        choices=["full_sequence", "tail_focus", "step_subset"],
        default="full_sequence",
        help="Embedding strategy to use for retrieval",
    )
    parser.add_argument(
        "--tail-steps",
        type=int,
        default=32,
        help="Number of trailing steps to keep when model-type=tail_focus",
    )
    parser.add_argument(
        "--subset-steps",
        default="",
        help="Comma-separated timestep indices for model-type=step_subset",
    )
    parser.add_argument(
        "--plot-dir",
        default="./analysis_plots_weather/retrieval_demo",
        help="Directory to store visualization outputs",
    )
    return parser.parse_args()


def parse_subset_steps(raw: str) -> List[int]:
    if not raw:
        return []
    tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
    return [int(tok) for tok in tokens]


def load_args_from_edict(config: Optional[Dict[str, Any]]) -> edict:
    """Load run parameters from an EasyDict (or plain dict) for notebook usage."""

    args_dict = dict(DEFAULT_NOTEBOOK_ARGS)
    if config is not None:
        for key, value in config.items():
            args_dict[key] = value

    args = edict(args_dict)

    int_fields = [
        "topk",
        "kb_stride",
        "batch_size",
        "num_workers",
        "sample_idx",
        "channel_idx",
        "inspect_topk",
        "tail_steps",
    ]
    for field in int_fields:
        args[field] = int(args[field])

    subset_field = args.subset_steps
    if isinstance(subset_field, str):
        args.subset_steps = parse_subset_steps(subset_field)
    elif isinstance(subset_field, (list, tuple)):
        args.subset_steps = [int(idx) for idx in subset_field]
    else:
        args.subset_steps = []

    return args


def visualize_sample(bundle: Dict[str, Any], output_dir: str) -> Path:
    """Plot history/future for the inspected sample plus its neighbors."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = bundle['sample']
    history = sample['history_channel'].numpy()
    future = sample['future_channel'].numpy()
    seq_len = history.shape[0]
    pred_len = future.shape[0]
    neighbors = bundle['neighbors']

    fig, ax = plt.subplots(figsize=(10, 4))
    x_hist = list(range(seq_len))
    x_fut = list(range(seq_len, seq_len + pred_len))
    ax.plot(x_hist, history, label='Sample history', color='#4C72B0', linewidth=2)
    ax.plot(x_fut, future, label='Sample future', color='#DD8452', linewidth=2)
    for neighbor in neighbors:
        n_hist = neighbor['history_channel'].numpy()
        n_fut = neighbor['future_channel'].numpy()
        ax.plot(x_hist, n_hist, color='#B0B0B0', linewidth=1, alpha=0.4)
        ax.plot(x_fut, n_fut, color='#B0B0B0', linewidth=1, alpha=0.4)
    ax.axvline(seq_len - 0.5, color='black', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_title(
        f"Sample {bundle['sample_idx']} ch {bundle['channel_idx']} | neighbors={len(neighbors)} | sig={bundle['signature']}"
    )
    ax.set_xlabel('Time step')
    ax.set_ylabel('Value')
    ax.legend(loc='upper left')
    fig.tight_layout()

    out_path = out_dir / f"sample_{bundle['sample_idx']}_ch{bundle['channel_idx']}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def compute_neighbor_variances(builder: RetrievalBuilder,
                               test_dataset: Any,
                               channel_idx: int = 0,
                               topk: Optional[int] = None) -> Dict[int, float]:
    """Map each test sample to the variance of its top-k neighbor histories."""

    if not getattr(builder, '_prepared', False):  # pylint: disable=protected-access
        raise RuntimeError('Builder must be built before computing neighbor variances.')

    dataset_len = len(test_dataset)
    k = builder.topk if topk is None else int(topk)
    variances: Dict[int, float] = {}

    for sample_idx in range(dataset_len):
        bundle = builder.get_sample_with_neighbors(
            split='test',
            sample_idx=sample_idx,
            channel_idx=channel_idx,
            topk=k,
        )
        neighbor_histories: List[np.ndarray] = []
        for neighbor in bundle['neighbors']:
            hist_tensor = neighbor['history']
            if isinstance(hist_tensor, torch.Tensor):
                hist_np = hist_tensor.flatten().detach().cpu().numpy()
            else:
                hist_np = np.asarray(hist_tensor, dtype=np.float32).reshape(-1)
            neighbor_histories.append(hist_np)

        if neighbor_histories:
            stacked = np.stack(neighbor_histories, axis=0)
            variances[sample_idx] = float(np.var(stacked, axis=0).mean())
        else:
            variances[sample_idx] = float('nan')

    return variances


def main(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run the retrieval demo either from CLI defaults or a notebook-supplied config."""

    if config is None:
        parsed_cli = parse_args()
        args = load_args_from_edict(edict(vars(parsed_cli)))
    else:
        args = load_args_from_edict(config)

    data_args = build_weather_args(batch_size=args.batch_size, num_workers=args.num_workers)

    print("Loading weather datasets...")
    train_set, val_set, test_set = load_datasets(data_args)

    model_config: Dict[str, Any] = {"type": args.model_type}
    if args.model_type == 'tail_focus':
        model_config['keep_steps'] = args.tail_steps
    if args.model_type == 'step_subset':
        if not args.subset_steps:
            raise ValueError("step_subset model_type requires subset_steps input")
        model_config['indices'] = args.subset_steps

    builder_config = build_builder_config(
        signature=args.signature,
        cache_dir=args.cache_dir,
        topk=args.topk,
        kb_stride=args.kb_stride,
        data_args=data_args,
        embedding_model_cfg=model_config,
    )

    print("Building retrieval caches (this may reuse existing artifacts)...")
    builder = RetrievalBuilder(builder_config, model=None)
    builder.build_if_needed(train_set, val_set, test_set)

    print("Retrieval build completed. Inspecting one sample...")
    sample_bundle = builder.get_sample_with_neighbors(
        split="test",
        sample_idx=args.sample_idx,
        channel_idx=args.channel_idx,
        topk=args.inspect_topk,
    )

    neighbors = sample_bundle["neighbors"]
    print(
        f"Sample split={sample_bundle['split']} idx={sample_bundle['sample_idx']} channel={sample_bundle['channel_idx']}"
    )
    print(f"Retrieved {len(neighbors)} neighbors (signature={sample_bundle['signature']}).")
    for entry in neighbors:
        print(
            " - rank={rank} dataset_idx={dataset} corpus_idx={corpus}".format(
                rank=entry['rank'],
                dataset=entry['dataset_index'],
                corpus=entry['corpus_index'],
            )
        )

    plot_path = visualize_sample(sample_bundle, args.plot_dir)
    print(f"Saved visualization to {plot_path}")
    return sample_bundle
if __name__ == "__main__":
    main()
