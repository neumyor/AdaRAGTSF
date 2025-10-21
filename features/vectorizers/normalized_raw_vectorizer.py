from __future__ import annotations

from typing import Iterable
import numpy as np

from contracts.vectorizer import IVectorizer


class NormalizedRawVectorizer(IVectorizer):
    """
    Vectorizer that standardizes each window before flattening.
    - Per-window standardization
    - Per-channel z-score by default: (x_t,c - mean_c) / max(std_c, eps)
      If per_channel is False, uses overall mean/std across the full window.
    Encoded vector shape: (S*C,)
    """

    def __init__(self, seq_len: int, channels: int, per_channel: bool = True, eps: float = 1e-6) -> None:
        self.seq_len = seq_len
        self.channels = channels
        self.per_channel = per_channel
        self.eps = eps

    @property
    def dim(self) -> int:
        return self.seq_len * self.channels

    def fit(self, data) -> "NormalizedRawVectorizer":
        # Stateless; keep interface
        return self

    def _normalize(self, item: np.ndarray) -> np.ndarray:
        if self.per_channel:
            # mean/std over time dimension for each channel
            mean = item.mean(axis=0, keepdims=True)  # (1,C)
            std = item.std(axis=0, keepdims=True)
            std = np.where(std < self.eps, self.eps, std)
            return (item - mean) / std
        else:
            mean = item.mean()
            std = item.std()
            std = self.eps if std < self.eps else std
            return (item - mean) / std

    def encode(self, items: Iterable[np.ndarray]) -> np.ndarray:
        vectors = [self.encode_one(x) for x in items]
        return np.stack(vectors, axis=0) if len(vectors) > 0 else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, item: np.ndarray) -> np.ndarray:
        assert item.ndim == 2 and item.shape[0] == self.seq_len and item.shape[1] == self.channels
        normed = self._normalize(item)
        return normed.reshape(-1).astype(np.float32)



