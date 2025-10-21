from __future__ import annotations

from typing import Iterable
import numpy as np

from contracts.vectorizer import IVectorizer


class RawVectorizer(IVectorizer):
    """
    Vectorizer that returns the raw sequence flattened.
    Input item shape: (S, C) -> Encoded vector: (S*C,)
    """

    def __init__(self, seq_len: int, channels: int) -> None:
        self.seq_len = seq_len
        self.channels = channels

    @property
    def dim(self) -> int:
        return self.seq_len * self.channels

    def fit(self, data) -> "RawVectorizer":
        # No-op for raw vectorizer; exists for interface symmetry
        return self

    def encode(self, items: Iterable[np.ndarray]) -> np.ndarray:
        vectors = [self.encode_one(x) for x in items]
        return np.stack(vectors, axis=0) if len(vectors) > 0 else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, item: np.ndarray) -> np.ndarray:
        assert item.ndim == 2 and item.shape[0] == self.seq_len and item.shape[1] == self.channels
        return item.reshape(-1).astype(np.float32)



