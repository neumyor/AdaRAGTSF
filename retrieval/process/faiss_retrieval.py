from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from contracts.retrieval import IRetrievalProcess

try:
    import faiss  # type: ignore
    _has_faiss = True
except Exception:
    faiss = None  # type: ignore
    _has_faiss = False


class FaissRetrieval(IRetrievalProcess):
    """
    FAISS-based retrieval supporting incremental build and persistence.

    Notes:
    - metric: "l2" or "ip". For cosine, normalize vectors and use "ip".
    - Only flat index is supported (IndexFlatL2 / IndexFlatIP).
    """

    def __init__(self, params: Optional[Dict] = None) -> None:
        if not _has_faiss:
            raise ImportError("faiss is required for FaissRetrieval")
        self.index = None
        self.meta: Optional[List[Dict]] = None
        self.metric = "l2"
        self.params: Dict = params.copy() if params else {}
        self.dim = 0

    # --- Compatibility path ---
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        dim = vectors.shape[1]
        self.begin_index(dim=dim, metric=self.metric or "l2", params=self.params)
        self.add(vectors, meta)

    # --- Incremental build API ---
    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        self.dim = int(dim)
        self.metric = metric or "l2"
        self.params = params.copy() if params else {}
        self.index = faiss.IndexFlatL2(self.dim) if self.metric == "l2" else faiss.IndexFlatIP(self.dim)

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")
        self.index.add(vectors)
        if meta is not None:
            if self.meta is None:
                self.meta = []
            self.meta.extend(meta)

    # --- Query ---
    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        k = min(top_k, self.index.ntotal)
        q = query_vec.reshape(1, -1).astype(np.float32)

        scores, idx = self.index.search(q, k)
        scores = scores[0]
        idx = idx[0]

        if filters:
            allow = set(filters.get("allow_indices", [])) if filters.get("allow_indices") else None
            exclude = set(filters.get("exclude_indices", [])) if filters.get("exclude_indices") else set()
            if allow is not None:
                pairs = [(i, s) for (i, s) in zip(idx.tolist(), scores.tolist()) if i in allow and i not in exclude]
            else:
                pairs = [(i, s) for (i, s) in zip(idx.tolist(), scores.tolist()) if i not in exclude]
        else:
            pairs = list(zip(idx.tolist(), scores.tolist()))
            
        result: List[Dict] = []
        kind = 'distance' if self.metric == 'l2' else 'similarity'
        metric_name = 'l2' if self.metric == 'l2' else 'ip'

        take = pairs[:k]
        ids_np = np.asarray([i for (i, _) in take], dtype=np.int64)
        cand_vecs = self._reconstruct(ids_np)

        for rank, pair in enumerate(take):
            i, sc = pair
            vec = cand_vecs[rank]
            result.append({
                "idx": int(i),
                "raw": vec,
                "kind": kind,
                "metric": metric_name,
                "score": float(sc),
                "meta": None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None,
                "rank": rank,
            })
        return result

    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("Index not built")

        ids_i64 = ids.astype(np.int64)
        out: List[np.ndarray] = []

        for i in ids_i64.tolist():
            v = self.index.reconstruct(int(i))
            out.append(np.array(v, dtype=np.float32))

        return np.stack(out, axis=0) if len(out) > 0 else np.zeros((0, self.dim), dtype=np.float32)


    # --- Batch Query ---
    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
    ) -> List[List[Dict]]:
        assert self.index is not None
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

        k = min(int(top_k), self.index.ntotal)
        Q = query_matrix.astype(np.float32)
        scores_all, idx_all = self.index.search(Q, k)

        results: List[List[Dict]] = []
        kind = 'distance' if self.metric == 'l2' else 'similarity'
        metric_name = 'l2' if self.metric == 'l2' else 'ip'

        for b in range(B):
            filters = per_query[b]
            if filters:
                allow = set(filters.get("allow_indices", [])) if filters.get("allow_indices") else None
                exclude = set(filters.get("exclude_indices", [])) if filters.get("exclude_indices") else set()
            else:
                allow = None
                exclude = set()

            scores = scores_all[b].tolist()
            idxs = idx_all[b].tolist()
            pairs = [(int(i), float(s)) for i, s in zip(idxs, scores)]
            if allow is not None:
                pairs = [(i, s) for (i, s) in pairs if i in allow and i not in exclude]
            else:
                pairs = [(i, s) for (i, s) in pairs if i not in exclude]

            take = pairs[:k]
            ids_np = np.asarray([i for (i, _) in take], dtype=np.int64)
            cand_vecs = self._reconstruct(ids_np)

            cur: List[Dict] = []
            for rank, (i, sc) in enumerate(take):
                vec = cand_vecs[rank]
                cur.append({
                    "idx": int(i),
                    "raw": vec,
                    "kind": kind,
                    "metric": metric_name,
                    "score": float(sc),
                    "meta": None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None,
                    "rank": rank,
                })
            results.append(cur)
        return results

