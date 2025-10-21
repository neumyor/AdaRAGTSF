from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import faiss  # type: ignore
    _has_faiss = True
except Exception:  # pragma: no cover - optional dependency
    faiss = None  # type: ignore
    _has_faiss = False

from contracts.retrieval import IRetrievalProcess


class CosineMemoryRetrieval(IRetrievalProcess):
    """
    In-memory retrieval using cosine similarity.
    Expects vectors to be shape (N, D) for the index and (D,) for queries.
    """

    def __init__(self, use_faiss: bool = False) -> None:
        self.index: Optional[np.ndarray] = None  # (N, D) normalized
        self.meta: Optional[List[Dict]] = None
        self.use_faiss = use_faiss and _has_faiss
        self._faiss_index = None

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        assert vectors.ndim == 2
        # L2-normalize to make dot-product equal cosine
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        self.index = (vectors / norms).astype(np.float32)
        self.meta = meta if meta is not None else [None] * vectors.shape[0]
        if self.use_faiss:
            dim = self.index.shape[1]
            # Cosine via inner product after normalization
            self._faiss_index = faiss.IndexFlatIP(dim)
            self._faiss_index.add(self.index)  # type: ignore[arg-type]

    def _cosine_scores(self, query_vec: np.ndarray) -> np.ndarray:
        assert self.index is not None
        q = query_vec.reshape(1, -1)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        return (self.index @ q.T).squeeze(1)  # (N,)

    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        k = min(top_k, self.index.shape[0])
        if self.use_faiss and self._faiss_index is not None:
            q = query_vec.reshape(1, -1)
            q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
            q = q.astype(np.float32)
            # search returns (D, I) with shapes (1, k)
            scores, indices = self._faiss_index.search(q, k)  # type: ignore[operator]
            scores = scores[0]
            idx = indices[0]
        else:
            scores = self._cosine_scores(query_vec)
            idx = np.argpartition(scores, kth=scores.shape[0]-k)[-k:]
            idx = idx[np.argsort(scores[idx])[::-1]]
            scores = scores.astype(np.float32)
        result: List[Dict] = []
        for rank, i in enumerate(idx.tolist()):
            result.append({
                "idx": int(i),
                "score": float(scores[rank] if scores.shape == (k,) else scores[i]),
                "weight": float(1.0 / k),
                "meta": None if self.meta is None else self.meta[i],
                "rank": rank,
            })
        return result

    def rerank(self, query, cands: List[Dict]) -> List[Dict]:
        return cands

    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        merged = [d for lst in lists for d in lst]
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return merged


