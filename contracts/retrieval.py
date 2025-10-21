from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np


class IRetrievalProcess(ABC):
    """
    Interface for vector-based retrieval, reranking, and fusion.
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


