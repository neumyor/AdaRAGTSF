from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np


class IRetrievalProcess(ABC):
    """
    Interface for vector-based retrieval, reranking, and fusion.

    Filters protocol (optional but recommended):
    - retrieve(..., filters: Optional[Dict]) may accept the following keys:
        * exclude_indices: List[int]      # indices to exclude from results
        * exclude_mask: np.ndarray(bool)  # shape (N,), True means exclude
        * allow_indices: List[int]        # optional allowlist (applied before excludes)
        * context: Dict                   # auxiliary info to assist masking
            - current_index: int          # index of the querying sample in the index space
            - n_train: int                # total number of entries in the index
            - seq_len: int                # encoder window length
            - pred_len: int               # prediction horizon

    Note: Not all implementations are required to enforce filters internally.
    For uniform masking across retrievers, use retrieval/process/wrappers.py
    (MaskedRetrieval) which applies masking client-side via oversampling.
    """

    @abstractmethod
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        """Build or update the index from vectors (N, D) and optional metadata."""

    @abstractmethod
    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        """
        Retrieve top_k candidates for the query vector.
        Returns a list of dicts containing at least: {"idx", "score", "meta"}.
        """

    @abstractmethod
    def rerank(self, query: Any, cands: List[Dict]) -> List[Dict]:
        """Optionally rerank candidates given raw query/context."""

    @abstractmethod
    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        """Fuse multiple candidate lists (e.g., different retrievers) into one ranked list."""


class IBuildableRetrieval(IRetrievalProcess):
    """
    Optional extended interface for large-scale, incremental, and persistent indexes.

    Implementations may override these methods to support streaming index build and persistence.
    Default implementations can delegate to build_index for compatibility.
    """

    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        """Initialize index structure with dimension and metric. params may include nlist, nprobe, pq_m, etc."""
        raise NotImplementedError

    def train(self, train_vectors: np.ndarray) -> None:
        """Optional: Train codebooks/centroids for IVF/PQ-like indexes. Flat indexes may ignore."""
        raise NotImplementedError

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        """Incrementally add a batch of vectors to the index."""
        raise NotImplementedError

    def finalize(self) -> None:
        """Finalize internal structures after incremental adds."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        """Persist index to disk for reuse across runs."""
        raise NotImplementedError

    def load(self, path: str) -> None:
        """Load a previously saved index from disk."""
        raise NotImplementedError


