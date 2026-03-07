from __future__ import annotations

from bisect import bisect_right
from typing import Dict, List, Optional, Tuple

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
        self._corpus_end_times: List[Tuple] = []

    # --- Compatibility path ---
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        dim = vectors.shape[1]
        self.begin_index(dim=dim, metric=self.metric or "l2", params=self.params)
        self.add(vectors, meta)

    # --- Incremental build API ---
    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        self.dim = int(dim)
        self.metric = (metric or "l2").lower()
        self.params = params.copy() if params else {}
        self.meta = None
        self._corpus_end_times = []
        self.index = faiss.IndexFlatL2(self.dim) if self.metric == "l2" else faiss.IndexFlatIP(self.dim)

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")

        vectors_np = np.asarray(vectors, dtype=np.float32)
        if vectors_np.ndim != 2:
            raise ValueError(f"vectors must be 2D, got shape={vectors_np.shape}")

        self.index.add(np.ascontiguousarray(vectors_np))
        if meta is not None:
            if len(meta) != vectors_np.shape[0]:
                raise ValueError(f"meta length ({len(meta)}) must match vectors rows ({vectors_np.shape[0]})")
            if self.meta is None:
                self.meta = []
            self.meta.extend(meta)
            for item in meta:
                time_pair = item.get("time_pair") if isinstance(item, dict) else None
                if time_pair is not None and len(time_pair) > 1:
                    self._corpus_end_times.append(tuple(time_pair[1]))
                else:
                    self._corpus_end_times.append(tuple())

    @staticmethod
    def _extract_exclude(filters: Optional[Dict]) -> set[int]:
        if not filters:
            return set()
        exclude = filters.get("exclude_indices")
        if not exclude:
            return set()
        return set(int(x) for x in exclude)

    @staticmethod
    def _extract_allow(filters: Optional[Dict]) -> Optional[set[int]]:
        if not filters:
            return None
        allow = filters.get("allow_indices")
        if allow is None:
            return None
        return set(int(x) for x in allow)

    def _extract_upper_id(self, filters: Optional[Dict]) -> Optional[int]:
        if not filters:
            return None

        causal_upper = filters.get("causal_upper_id")
        if causal_upper is not None:
            return int(causal_upper)

        retrieval_target = str(filters.get("retrieval_target", "values"))
        if retrieval_target != "values":
            return None

        query_pair = filters.get("query_time_pair")
        if query_pair is None or len(query_pair) == 0:
            return None

        earliest_q = tuple(query_pair[0])
        if len(self._corpus_end_times) != int(self.index.ntotal) or any(len(t) == 0 for t in self._corpus_end_times):
            return None
        return int(bisect_right(self._corpus_end_times, earliest_q))

    def _post_filter(
        self,
        idx_row: np.ndarray,
        score_row: np.ndarray,
        top_k: int,
        upper_id: Optional[int],
        exclude: set[int],
        allow: Optional[set[int]],
    ) -> List[tuple[int, float]]:
        out: List[tuple[int, float]] = []
        for i, s in zip(idx_row.tolist(), score_row.tolist()):
            ii = int(i)
            if ii == -1:
                continue
            if upper_id is not None and ii >= upper_id:
                continue
            if allow is not None and ii not in allow:
                continue
            if ii in exclude:
                continue
            out.append((ii, float(s)))
            if len(out) >= top_k:
                break
        return out

    def _to_result(self, selected: List[tuple[int, float]]) -> List[Dict]:
        if not selected:
            return []

        ids_np = np.asarray([i for i, _ in selected], dtype=np.int64)
        cand_vecs = self._reconstruct(ids_np)

        kind = 'distance' if self.metric == 'l2' else 'similarity'
        metric_name = 'l2' if self.metric == 'l2' else 'ip'

        result: List[Dict] = []
        for rank, (i, sc) in enumerate(selected):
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

    # --- Query ---
    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None, oversample: int = 4) -> List[Dict]:
        assert self.index is not None
        if top_k <= 0 or self.index.ntotal == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)

        # Initial k with oversampling, capped by ntotal
        ntotal = int(self.index.ntotal)
        k = min(max(top_k, 1) * max(oversample, 1), ntotal)

        exclude = self._extract_exclude(filters)
        allow = self._extract_allow(filters)
        upper_id = self._extract_upper_id(filters)

        filtered_idx: List[tuple[int, float]] = []

        while True:
            scores, idx = self.index.search(q, k)
            filtered_idx = self._post_filter(idx[0], scores[0], top_k=top_k, upper_id=upper_id, exclude=exclude, allow=allow)

            if len(filtered_idx) >= top_k or k >= ntotal:
                break
            # Increase k to fetch more results, capped by ntotal
            k = min(k * 2, ntotal)

        return self._to_result(filtered_idx[:top_k])

    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("Index not built")

        ids_i64 = ids.astype(np.int64)
        out: List[np.ndarray] = []

        for i in ids_i64.tolist():
            v = self.index.reconstruct(int(i))
            out.append(np.array(v, dtype=np.float32))

        return np.stack(out, axis=0) if len(out) > 0 else np.zeros((0, self.dim), dtype=np.float32)


    def _reconstruct_many(self, ids: np.ndarray) -> Dict[int, np.ndarray]:
        """
        Reconstruct a set of unique ids and return a mapping from id -> vector.
        """
        if ids.size == 0:
            return {}
        unique_ids = np.unique(ids.astype(np.int64))
        vecs = self._reconstruct(unique_ids)
        return {int(i): vecs[j] for j, i in enumerate(unique_ids.tolist())}


    # --- Batch Query ---
    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
        oversample: int = 4,
    ) -> List[List[Dict]]:
        """
        Batch retrieval by calling retrieve() for each query.
        
        Args:
            query_matrix: (B, D) array of query vectors
            top_k: number of neighbors to retrieve per query
            filters_list: optional list of filter dicts, one per query (or None, or length-1)
            oversample: initial oversampling factor for candidate search
        
        Returns:
            List of results, one per query. Each result is a list of dicts as returned by retrieve().
        """
        assert self.index is not None
        if query_matrix.ndim != 2:
            raise ValueError("query_matrix must be 2D (B, D)")
        B = int(query_matrix.shape[0])
        if B == 0 or top_k <= 0 or self.index.ntotal == 0:
            return [[] for _ in range(B)]

        Q = query_matrix.astype(np.float32)

        # Normalize filters_list to per-query list
        if filters_list is None:
            per_query: List[Optional[Dict]] = [None] * B
        elif len(filters_list) == B:
            per_query = list(filters_list)
        elif len(filters_list) == 1:
            per_query = [filters_list[0]] * B
        else:
            raise ValueError("filters_list must be None, length 1, or match batch size")

        exclude_sets: List[set[int]] = []
        allow_sets: List[Optional[set[int]]] = []
        upper_ids: List[Optional[int]] = []
        for f in per_query:
            exclude_sets.append(self._extract_exclude(f))
            allow_sets.append(self._extract_allow(f))
            upper_ids.append(self._extract_upper_id(f))

        ntotal = int(self.index.ntotal)
        k = min(max(top_k, 1) * max(oversample, 1), ntotal)

        # Search-expand loop shared for the whole batch
        selected_per_query: List[List[tuple[int, float]]] = [[] for _ in range(B)]
        while True:
            scores, idx = self.index.search(Q, k)  # shapes: (B, k)

            # Per-query filtering while preserving order
            all_ok = True
            for b in range(B):
                cur = self._post_filter(
                    idx[b],
                    scores[b],
                    top_k=top_k,
                    upper_id=upper_ids[b],
                    exclude=exclude_sets[b],
                    allow=allow_sets[b],
                )
                if len(cur) < top_k:
                    all_ok = False
                selected_per_query[b] = cur

            if all_ok or k >= ntotal:
                break
            k = min(k * 2, ntotal)

        # Collect unique ids to reconstruct once
        all_ids: List[int] = []
        for cur in selected_per_query:
            all_ids.extend([i for i, _ in cur])
        if len(all_ids) == 0:
            return [[] for _ in range(B)]

        id_to_vec = self._reconstruct_many(np.asarray(all_ids, dtype=np.int64))

        # Build results
        results: List[List[Dict]] = []
        for b in range(B):
            cur = selected_per_query[b][:top_k]
            batch_out: List[Dict] = []
            kind = 'distance' if self.metric == 'l2' else 'similarity'
            metric_name = 'l2' if self.metric == 'l2' else 'ip'
            for rank, (i, sc) in enumerate(cur):
                vec = id_to_vec.get(int(i))
                if vec is None:
                    continue
                batch_out.append({
                    "idx": int(i),
                    "raw": vec,
                    "kind": kind,
                    "metric": metric_name,
                    "score": float(sc),
                    "meta": None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None,
                    "rank": rank,
                })
            results.append(batch_out)

        return results
