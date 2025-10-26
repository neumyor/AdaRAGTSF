"""
Masking policies for retrieval-time exclusion.

This module defines a minimal strategy interface to generate boolean masks that
indicate which index entries should be excluded during retrieval. Policies are
kept model-agnostic and operate on simple scalar context (e.g., current index,
sequence/prediction lengths, total number of training windows).

Design goals:
- Decouple masking logic from specific retrievers
- Allow composition of multiple mask policies
- Keep the policy API lightweight to simplify downstream integration
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np


class IMaskPolicy:
    """
    Interface for building a retrieval-time exclusion mask.

    Implementations must return a boolean array of shape (N,), where N is the
    number of entries in the retrieval index. A value of True indicates that
    the corresponding entry should be excluded from candidates.
    """

    def build_mask(self, N: int, context: Dict) -> np.ndarray:
        raise NotImplementedError


class SlidingWindowMaskPolicy(IMaskPolicy):
    """
    Mask out a symmetric neighborhood around the current window index.

    By default, the half-window size equals seq_len + pred_len - 1, matching
    RAFT's original self-masking behavior in layers/Retrieval.py, which
    prevents trivial lookups and information leakage around the current sample.

    Parameters (via constructor or context overrides):
    - half_window: Optional[int]  # if provided, overrides seq_len+pred_len-1
    """

    def __init__(self, half_window: Optional[int] = None) -> None:
        self.half_window = half_window

    def build_mask(self, N: int, context: Dict) -> np.ndarray:
        current_index = int(context.get("current_index", -1))
        seq_len = int(context.get("seq_len", 0))
        pred_len = int(context.get("pred_len", 0))

        if current_index < 0 or N <= 0:
            return np.zeros((N,), dtype=bool)

        hw = int(self.half_window) if self.half_window is not None else max(0, seq_len + pred_len - 1)
        left = max(0, current_index - hw)
        right = min(N - 1, current_index + hw)

        mask = np.zeros((N,), dtype=bool)
        if right >= left:
            mask[left : right + 1] = True
        return mask


class IndexListMaskPolicy(IMaskPolicy):
    """
    Mask out an explicit list of indices.
    """

    def __init__(self, indices: Optional[List[int]] = None) -> None:
        self.indices = indices or []

    def build_mask(self, N: int, context: Dict) -> np.ndarray:
        mask = np.zeros((N,), dtype=bool)
        if len(self.indices) == 0 or N <= 0:
            return mask
        idx = np.asarray([i for i in self.indices if 0 <= i < N], dtype=np.int64)
        if idx.size > 0:
            mask[idx] = True
        return mask


class CompositeMaskPolicy(IMaskPolicy):
    """
    Compose multiple policies using element-wise OR of their masks.
    """

    def __init__(self, policies: List[IMaskPolicy]):
        self.policies = list(policies)

    def build_mask(self, N: int, context: Dict) -> np.ndarray:
        if N <= 0:
            return np.zeros((0,), dtype=bool)
        agg = np.zeros((N,), dtype=bool)
        for p in self.policies:
            try:
                cur = p.build_mask(N, context)
            except Exception:
                # Be conservative: ignore broken policy instead of failing retrieval
                cur = np.zeros((N,), dtype=bool)
            if cur is not None and cur.shape == (N,) and cur.dtype == bool:
                agg |= cur
        return agg


def merge_exclude_masks(N: int, masks: List[np.ndarray]) -> np.ndarray:
    """
    Merge multiple boolean exclude masks into one via OR. Invalid masks are ignored.
    """
    if N <= 0:
        return np.zeros((0,), dtype=bool)
    out = np.zeros((N,), dtype=bool)
    for m in masks:
        if m is not None and isinstance(m, np.ndarray) and m.dtype == bool and m.shape == (N,):
            out |= m
    return out


def filters_from_mask(mask: np.ndarray) -> Dict:
    """
    Convert a boolean mask into the unified filters dict expected by retrievers.
    True indicates exclusion.
    """
    assert mask.ndim == 1
    return {"exclude_mask": mask}


