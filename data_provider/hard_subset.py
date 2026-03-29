"""High-difficulty subset dataset utilities.

This module wraps existing datasets (Dataset_Custom / Dataset_ETT_*) and exposes
subset filtering based on externally generated difficulty files.

Difficulty file format compatibility:
- Preferred: ``(N, 2)`` numpy array where column 0 is sample index and column 1 is score.
- Also supports 1-D score vectors (index assumed as ``np.arange(N)``).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from torch.utils.data import DataLoader, Dataset


class HardSubsetDataset(Dataset):
    """Subset wrapper for selecting hard/easy samples from an existing dataset.

    Args:
        base_dataset: Original dataset object with ``__getitem__`` returning
            ``(index, seq_x, seq_y, seq_x_mark, seq_y_mark)``.
        difficulty_path: Path to difficulty file (.npy), either shape (N,2)
            or shape (N,).
        threshold: Fixed threshold in [0, 1]. Samples with score >= threshold
            are considered hard.
        quantile: If ``threshold`` is None, compute threshold by quantile over
            available scores.
        mode: ``'hard'`` or ``'easy'``.
        return_original_index: If True, keep original index in first field.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        difficulty_path: str,
        threshold: Optional[float] = None,
        quantile: float = 0.8,
        mode: str = "hard",
        return_original_index: bool = True,
    ) -> None:
        if mode not in {"hard", "easy"}:
            raise ValueError("mode must be 'hard' or 'easy'")
        if threshold is None and not (0.0 < quantile < 1.0):
            raise ValueError("quantile must be in (0,1) when threshold is None")

        self.base_dataset = base_dataset
        self.difficulty_path = difficulty_path
        self.mode = mode
        self.return_original_index = return_original_index

        indices, scores = self._load_difficulty(difficulty_path)
        self.score_map = {int(i): float(s) for i, s in zip(indices.tolist(), scores.tolist())}

        valid_indices, valid_scores = self._collect_valid_scores()
        if threshold is None:
            self.threshold = float(np.quantile(valid_scores, quantile)) if valid_scores.size else 1.0
        else:
            self.threshold = float(threshold)

        if mode == "hard":
            mask = valid_scores >= self.threshold
        else:
            mask = valid_scores < self.threshold

        self.sample_indices = valid_indices[mask].astype(np.int64, copy=False)
        self.sample_scores = valid_scores[mask].astype(np.float32, copy=False)

    @staticmethod
    def _load_difficulty(path: str) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 2 and arr.shape[1] == 2:
            idx = arr[:, 0].astype(np.int64, copy=False)
            val = arr[:, 1].astype(np.float32, copy=False)
            return idx, val
        if arr.ndim == 1:
            idx = np.arange(arr.shape[0], dtype=np.int64)
            val = arr.astype(np.float32, copy=False)
            return idx, val
        raise ValueError("Unsupported difficulty format. Expected (N,2) or (N,)")

    def _collect_valid_scores(self) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.base_dataset)
        idx = np.arange(n, dtype=np.int64)
        scores = np.array([self.score_map.get(int(i), np.nan) for i in idx], dtype=np.float32)
        valid = np.isfinite(scores)
        return idx[valid], scores[valid]

    def __len__(self) -> int:
        return int(self.sample_indices.shape[0])

    def __getitem__(self, item: int):
        orig_idx = int(self.sample_indices[item])
        _, seq_x, seq_y, seq_x_mark, seq_y_mark = self.base_dataset[orig_idx]
        if self.return_original_index:
            index_out = orig_idx
        else:
            index_out = item
        return index_out, seq_x, seq_y, seq_x_mark, seq_y_mark


def build_hard_subset_loader(
    base_dataset: Dataset,
    difficulty_path: str,
    *,
    threshold: Optional[float] = None,
    quantile: float = 0.8,
    mode: str = "hard",
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False,
) -> Tuple[HardSubsetDataset, DataLoader]:
    """Build hard/easy subset dataloader from an existing dataset instance."""
    subset = HardSubsetDataset(
        base_dataset=base_dataset,
        difficulty_path=difficulty_path,
        threshold=threshold,
        quantile=quantile,
        mode=mode,
    )
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )
    return subset, loader
