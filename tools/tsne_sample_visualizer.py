#!/usr/bin/env python3
"""t-SNE visualizations for dataset samples using RAF datasets."""
import argparse
import os
from types import SimpleNamespace
from typing import Iterable, List, Tuple

import matplotlib
import numpy as np
from sklearn.manifold import TSNE

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider


def _normalize_split(split: str) -> str:
    mapping = {'train': 'train', 'val': 'val', 'validation': 'val', 'test': 'test'}
    key = split.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported split '{split}'. Use train/val/test.")
    return mapping[key]


def _build_dataset_args(cli_args: argparse.Namespace) -> SimpleNamespace:
    names = ['data', 'root_path', 'data_path', 'features', 'target', 'freq',
             'seq_len', 'label_len', 'pred_len', 'batch_size', 'num_workers',
             'channel_limit', 'augmentation_ratio', 'embed']
    payload = {name: getattr(cli_args, name) for name in names}
    return SimpleNamespace(**payload)


def _collect_sequences(dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_vectors: List[np.ndarray] = []
    combined_vectors: List[np.ndarray] = []
    dataset_indices: List[int] = []
    total = len(dataset)
    print(f"Loading {total} samples from dataset...")
    for i in range(total):
        dataset_idx, seq_x, seq_y, _, _ = dataset[i]
        seq_x = np.asarray(seq_x, dtype=np.float32)
        seq_y = np.asarray(seq_y, dtype=np.float32)
        input_vectors.append(seq_x.reshape(-1))
        combined_vectors.append(np.concatenate([seq_x.reshape(-1), seq_y.reshape(-1)], axis=0))
        dataset_indices.append(int(dataset_idx))
    inputs = np.stack(input_vectors)
    combined = np.stack(combined_vectors)
    return inputs, combined, np.asarray(dataset_indices, dtype=np.int64)


def _resolve_perplexity(requested: float, sample_count: int) -> float:
    if sample_count < 2:
        raise ValueError('Need at least two samples for t-SNE.')
    max_valid = max(2.0, sample_count - 1.0)
    adjusted = min(requested, max_valid - 1e-6)
    return max(2.0, adjusted)


def _fit_tsne(features: np.ndarray, perplexity: float, iterations: int, seed: int) -> np.ndarray:
    effective_perp = _resolve_perplexity(perplexity, features.shape[0])
    print(f"Running t-SNE on {features.shape[0]} samples (perplexity={effective_perp:.2f})...")
    tsne = TSNE(
        n_components=2,
        perplexity=effective_perp,
        random_state=seed,
        init='pca',
        learning_rate='auto',
    )
    return tsne.fit_transform(features)


def _plot_embedding(points: np.ndarray,
                    dataset_indices: np.ndarray,
                    highlight_ids: Iterable[int],
                    title: str,
                    output_path: str) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], s=10, color='tab:gray', alpha=0.35, label='All samples')

    highlight_ids = list(dict.fromkeys(highlight_ids))
    cmap = plt.cm.get_cmap('tab10', max(1, len(highlight_ids)))
    found_any = False
    for idx, sample_id in enumerate(highlight_ids):
        mask = dataset_indices == sample_id
        if not mask.any():
            print(f"Warning: sample id {sample_id} not found in dataset indices.")
            continue
        found_any = True
        coords = points[mask]
        color = cmap(idx)
        plt.scatter(coords[:, 0], coords[:, 1], s=80, color=color, edgecolors='black', linewidths=0.6,
                    label=f'ID {sample_id}')
        for point in coords:
            plt.annotate(str(sample_id), xy=(point[0], point[1]), xytext=(6, 6), textcoords='offset points',
                         fontsize=9, color='black')

    if found_any:
        plt.legend(loc='best', fontsize=8)
    plt.title(title)
    plt.xlabel('TSNE-1')
    plt.ylabel('TSNE-2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()
    print(f"Saved {output_path}")


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='t-SNE visualization for dataset inputs and input+output sequences.')
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--root_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--features', type=str, default='M', choices=['S', 'M', 'MS'])
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seq_len', type=int, default=336)
    parser.add_argument('--label_len', type=int, default=168)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--channel_limit', type=int, default=-1)
    parser.add_argument('--augmentation_ratio', type=float, default=0.0)
    parser.add_argument('--embed', type=str, default='timeF')

    parser.add_argument('--split', type=str, required=True, choices=['train', 'val', 'test'])
    parser.add_argument('--sample_ids', type=int, nargs='+', required=True, help='Dataset indices to highlight on the plots.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to store the generated figures.')
    parser.add_argument('--perplexity', type=float, default=30.0)
    parser.add_argument('--tsne_iter', type=int, default=1000)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--dataset_name', type=str, default='', help='Optional alias for plot titles.')
    return parser.parse_args()


def main() -> None:
    args = parse_cli()
    split = _normalize_split(args.split)
    dataset_label = args.dataset_name or args.data

    dataset_args = _build_dataset_args(args)
    dataset, _ = data_provider(dataset_args, flag=split)

    input_vectors, combined_vectors, dataset_indices = _collect_sequences(dataset)

    input_embedding = _fit_tsne(input_vectors, args.perplexity, args.tsne_iter, args.random_seed)
    combined_embedding = _fit_tsne(combined_vectors, args.perplexity, args.tsne_iter, args.random_seed)

    os.makedirs(args.output_dir, exist_ok=True)
    input_fig = os.path.join(args.output_dir, f'{dataset_label}_{split}_inputs_tsne.png')
    combined_fig = os.path.join(args.output_dir, f'{dataset_label}_{split}_input_output_tsne.png')

    title_inputs = f'{dataset_label} | {split} | Input Sequences'
    title_combined = f'{dataset_label} | {split} | Input+Output Sequences'

    _plot_embedding(input_embedding, dataset_indices, args.sample_ids, title_inputs, input_fig)
    _plot_embedding(combined_embedding, dataset_indices, args.sample_ids, title_combined, combined_fig)


if __name__ == '__main__':
    main()
