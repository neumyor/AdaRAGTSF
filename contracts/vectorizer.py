from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable
import numpy as np


class IVectorizer(ABC):
    """
    Interface for converting raw items into dense vectors.
    Implementations should be stateless or hold only fit-time params
    that define deterministic encoding.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimension of the encoded vectors."""

    @abstractmethod
    def fit(self, data: Any) -> "IVectorizer":
        """Fit on data (optional). Should return self for chaining."""

    @abstractmethod
    def encode(self, items: Iterable[Any]) -> np.ndarray:
        """Encode an iterable of items to shape (N, dim)."""

    @abstractmethod
    def encode_one(self, item: Any) -> np.ndarray:
        """Encode a single item to shape (dim,)."""


    # Optional convenience for large datasets; default implementation yields encode_one
    def encode_iter(self, items: Iterable[Any], batch_size: int = 1024):
        """
        Iterate over items and yield mini-batches of encoded vectors (B, dim).
        Implementations may override for efficiency; the default uses encode_one.
        """
        batch = []
        for it in items:
            batch.append(self.encode_one(it))
            if len(batch) >= batch_size:
                yield np.stack(batch, axis=0)
                batch = []
        if len(batch) > 0:
            yield np.stack(batch, axis=0)


