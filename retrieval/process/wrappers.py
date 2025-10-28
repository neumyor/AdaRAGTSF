"""
Retrieval wrappers providing cross-retriever masking with oversampling.

This module defines a generic MaskedRetrieval wrapper that can be used to apply
retrieval-time exclusion masks uniformly across different IRetrievalProcess
implementations. The wrapper performs client-side filtering by oversampling from
the base retriever, then removing excluded candidates and truncating to top_k.

Rationale:
- Avoid duplicating masking logic inside every retriever
- Keep the IRetrievalProcess interface intact while standardizing filters
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from contracts.retrieval import IRetrievalProcess
from retrieval.masking import IMaskPolicy, CompositeMaskPolicy, merge_exclude_masks


class MaskedRetrieval(IRetrievalProcess):
    """
    Wrapper that enforces masking policies at retrieval time.

    Behavior:
    - Builds mask from configured policies using provided context (if any)
    - Merges with external filters (exclude_mask / exclude_indices) if provided
    - Oversamples candidates from base retriever and filters client-side
    - Truncates to top_k after filtering, preserving base retriever order
    """

    def __init__(self, base: IRetrievalProcess, policy: Optional[IMaskPolicy] = None, oversample_factor: int = 4, max_tries: int = 2):
        self.base = base
        self.policy = policy
        self.oversample_factor = max(1, int(oversample_factor))
        self.max_tries = max(1, int(max_tries))

    # ---- IRetrievalProcess passthroughs ----
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        self.base.build_index(vectors, meta)

    # ---- Masked retrieve ----
    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        filters = filters or {}
        # Determine index size if available from base (optional enhancement)
        # We rely on filters['context']['n_train'] when provided.
        context = filters.get('context', {}) or {}
        N = int(context.get('n_train', -1))

        # Build policy mask if possible
        masks: List[np.ndarray] = []
        if self.policy is not None and N > 0:
            try:
                masks.append(self.policy.build_mask(N, context))
            except Exception:
                pass

        # External exclude_mask
        ext_mask = filters.get('exclude_mask', None)
        if isinstance(ext_mask, np.ndarray) and ext_mask.dtype == bool and (N <= 0 or ext_mask.shape == (N,)):
            masks.append(ext_mask)

        # External exclude_indices
        ext_indices = filters.get('exclude_indices', None)
        if isinstance(ext_indices, list) and len(ext_indices) > 0 and N > 0:
            m = np.zeros((N,), dtype=bool)
            valid = [i for i in ext_indices if isinstance(i, int) and 0 <= i < N]
            if len(valid) > 0:
                m[np.asarray(valid, dtype=np.int64)] = True
                masks.append(m)

        merged_mask = merge_exclude_masks(N, masks) if (N > 0 and len(masks) > 0) else None

        # Oversample then filter client-side
        factor = self.oversample_factor
        tries = self.max_tries
        k_target = int(min(top_k, max(0, N) if N > 0 else top_k))

        result: List[Dict] = []
        seen = set()
        for _ in range(tries):
            k_req = max(k_target * factor, k_target)
            raw = self.base.retrieve(query_vec, top_k=k_req, filters=filters)
            for d in raw:
                idx = int(d.get('idx', -1))
                if idx < 0:
                    continue
                if idx in seen:
                    continue
                if merged_mask is not None and N > 0 and 0 <= idx < N and merged_mask[idx]:
                    continue
                result.append(d)
                seen.add(idx)
                if len(result) >= k_target:
                    break
            if len(result) >= k_target:
                break

        # Truncate to k_target if overshoot; otherwise return what we have
        if k_target > 0:
            result = result[:k_target]
        return result


    # ---- Batched masked retrieve ----
    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
    ) -> List[List[Dict]]:
        if query_matrix.ndim != 2:
            raise ValueError('query_matrix must be 2D (B, D)')
        B = int(query_matrix.shape[0])

        # Normalize filters list
        if filters_list is None:
            per_query: List[Optional[Dict]] = [None] * B
        elif len(filters_list) == B:
            per_query = list(filters_list)
        elif len(filters_list) == 1:
            per_query = [filters_list[0]] * B
        else:
            raise ValueError('filters_list must be None, length 1, or match batch size')

        out: List[List[Dict]] = []
        for i in range(B):
            out.append(self.retrieve(query_matrix[i], top_k=top_k, filters=per_query[i]))
        return out

