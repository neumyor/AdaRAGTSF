from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np


class IRetrievalProcess(ABC):
    """
    Interface for vector-based retrieval.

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


    # Optional batch API with a sensible default fallback
    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
    ) -> List[List[Dict]]:
        """
        Retrieve for a batch of queries of shape (B, D).
        filters_list may be:
          - None: no filters for all queries
          - [Dict or None] with length B: per-query filters
          - [single Dict]: applied to all queries
        Returns a list (length B) of retrieval result lists.
        """
        if query_matrix.ndim != 2:
            raise ValueError("query_matrix must be 2D (B, D)")

        B = int(query_matrix.shape[0])
        # Normalize filters_list to per-query list
        if filters_list is None:
            per_query: List[Optional[Dict]] = [None] * B
        elif len(filters_list) == B:
            per_query = list(filters_list)
        elif len(filters_list) == 1:
            per_query = [filters_list[0]] * B
        else:
            raise ValueError("filters_list must be None, length 1, or match batch size")

        results: List[List[Dict]] = []
        for i in range(B):
            res = self.retrieve(query_matrix[i], top_k=top_k, filters=per_query[i])
            results.append(res)
        return results

