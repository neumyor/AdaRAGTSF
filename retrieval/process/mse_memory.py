from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import warnings

try:
    import faiss  # type: ignore
    _has_faiss = True
except Exception:  # pragma: no cover - optional dependency
    faiss = None  # type: ignore
    _has_faiss = False

from contracts.retrieval import IRetrievalProcess


class MSEMemoryRetrieval(IRetrievalProcess):
    """
    In-memory retrieval using negative MSE as similarity.
    Expects vectors to be raw flattened sequences of shape (S*C,).
    """

    def __init__(self, use_faiss: bool = False) -> None:
        self.index: Optional[np.ndarray] = None  # (N, D)
        self.meta: Optional[List[Dict]] = None
        self.use_faiss = use_faiss and _has_faiss
        if use_faiss and not _has_faiss:
            warnings.warn("Faiss not available; falling back to numpy for MSEMemoryRetrieval")
        self._faiss_index = None

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        assert vectors.ndim == 2
        self.index = vectors.astype(np.float32)
        self.meta = meta if meta is not None else [None] * vectors.shape[0]
        if self.use_faiss:
            print(f"faiss enabled, index shape: {self.index.shape}")
            dim = self.index.shape[1]
            # L2 index gives squared L2 distances; ranking matches MSE
            self._faiss_index = faiss.IndexFlatL2(dim)
            self._faiss_index.add(self.index)  # type: ignore[arg-type]

    def _neg_mse_scores(self, query_vec: np.ndarray) -> np.ndarray:
        assert self.index is not None
        diffs = self.index - query_vec.reshape(1, -1)
        mse = (diffs ** 2).mean(axis=1)  # (N,)
        return -mse  # higher is better

    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        k = min(top_k, self.index.shape[0])
        if self.use_faiss and self._faiss_index is not None:
            q = query_vec.reshape(1, -1).astype(np.float32)
            # Faiss returns squared L2 distances ascending
            dists, indices = self._faiss_index.search(q, k)  # type: ignore[operator]
            dists = dists[0]
            idx = indices[0]
            # Convert squared L2 to negative MSE to keep score semantics
            D = float(self.index.shape[1])
            scores = -(dists / D)
            # Faiss already returns in ascending distance which equals descending score
            paired = list(zip(idx.tolist(), scores.tolist()))
        else:
            scores = self._neg_mse_scores(query_vec)
            idx = np.argpartition(-scores, kth=k-1)[:k]
            idx = idx[np.argsort(scores[idx])[::-1]]
            paired = [(int(i), float(scores[i])) for i in idx.tolist()]
        result: List[Dict] = []
        for rank, (i, sc) in enumerate(paired):
            result.append({
                "idx": int(i),
                "score": float(sc),
                "weight": float(1.0 / k),
                "meta": None if self.meta is None else self.meta[i],
                "rank": rank,
            })
        return result

    def rerank(self, query, cands: List[Dict]) -> List[Dict]:
        return cands

    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        # Simple concat + sort by score for baseline
        merged = [d for lst in lists for d in lst]
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return merged



