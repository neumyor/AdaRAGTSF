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


class FaissRetrievalV2(IRetrievalProcess):
    """
    FAISS retrieval v2:
    - Uses IndexIDMap2(IndexFlatL2 / IndexFlatIP)
    - Supports causal range constraint with IDSelectorRange during search
    - Keeps compatibility with the original retrieval output format

    Notes
    -----
    - metric: "l2" or "ip". For cosine similarity, normalize vectors and use "ip".
    - IDs are assigned incrementally on add(): [0, 1, 2, ...].
    - Causal upper bound is interpreted as an exclusive bound: valid id in [0, upper_id).
    """

    def __init__(self, params: Optional[Dict] = None) -> None:
        if not _has_faiss:
            raise ImportError("faiss is required for FaissRetrievalV2")

        self.index = None
        self.metric = "l2"
        self.params: Dict = params.copy() if params else {}
        self.dim = 0
        self.next_id = 0
        self.meta_by_id: Dict[int, Dict] = {}
        self._corpus_end_times: List[Tuple] = []

    # -----------------------------
    # Build API
    # -----------------------------
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        self.begin_index(dim=int(vectors_np.shape[1]), metric=self.metric or "l2", params=self.params)
        self.add(vectors_np, meta)

    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        self.dim = int(dim)
        self.metric = str(metric or "l2").lower()
        self.params = params.copy() if params else {}
        self.next_id = 0
        self.meta_by_id = {}
        self._corpus_end_times = []

        if self.metric == "l2":
            base_index = faiss.IndexFlatL2(self.dim)
        elif self.metric == "ip":
            base_index = faiss.IndexFlatIP(self.dim)
        else:
            raise ValueError(f"Unsupported metric '{self.metric}', expected 'l2' or 'ip'")

        self.index = faiss.IndexIDMap2(base_index)

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")

        vectors_np = self._as_2d_float32(vectors)
        n = int(vectors_np.shape[0])
        if n == 0:
            return

        ids = np.arange(self.next_id, self.next_id + n, dtype=np.int64)
        self.index.add_with_ids(vectors_np, ids)

        if meta is not None:
            if len(meta) != n:
                raise ValueError(f"meta length ({len(meta)}) must match vectors rows ({n})")
            for local_i, doc in enumerate(meta):
                self.meta_by_id[int(ids[local_i])] = doc
                time_pair = doc.get("time_pair") if isinstance(doc, dict) else None
                if time_pair is not None and len(time_pair) > 1:
                    self._corpus_end_times.append(tuple(time_pair[1]))
                else:
                    self._corpus_end_times.append(tuple())

        self.next_id += n

    # -----------------------------
    # Query helpers
    # -----------------------------
    @staticmethod
    def _as_2d_float32(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape={arr.shape}")
        return np.ascontiguousarray(arr)

    def _extract_upper_id(self, filters: Optional[Dict]) -> Optional[int]:
        if not filters:
            return None

        if filters.get("causal_upper_id") is not None:
            return int(filters["causal_upper_id"])

        retrieval_target = str(filters.get("retrieval_target", "values"))
        if retrieval_target == "values":
            query_pair = filters.get("query_time_pair")
            if (
                query_pair is not None
                and len(query_pair) > 0
                and len(self._corpus_end_times) == self.next_id
                and all(len(t) > 0 for t in self._corpus_end_times)
            ):
                earliest_q = tuple(query_pair[0])
                return int(bisect_right(self._corpus_end_times, earliest_q))

        q_start = filters.get("query_start_index")
        if q_start is not None:
            win = filters.get("window_size", self.params.get("window_size", self.dim))
            return int(q_start) - int(win) + 1

        return None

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

    def _search_once(self, q: np.ndarray, k: int, upper_id: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
        assert self.index is not None

        if upper_id is None:
            return self.index.search(q, k)

        if upper_id <= 0:
            d = np.full((q.shape[0], k), np.inf, dtype=np.float32)
            i = np.full((q.shape[0], k), -1, dtype=np.int64)
            return d, i

        selector = faiss.IDSelectorRange(0, int(upper_id))
        params = faiss.SearchParameters(sel=selector)
        return self.index.search(q, k, params=params)

    def _post_filter(
        self,
        idx_row: np.ndarray,
        score_row: np.ndarray,
        top_k: int,
        upper_id: Optional[int],
        exclude: set[int],
        allow: Optional[set[int]],
    ) -> List[Tuple[int, float]]:
        out: List[Tuple[int, float]] = []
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

    def _to_result(self, pairs: List[Tuple[int, float]]) -> List[Dict]:
        if not pairs:
            return []

        ids_np = np.asarray([i for i, _ in pairs], dtype=np.int64)
        vecs = self._reconstruct(ids_np)

        kind = "distance" if self.metric == "l2" else "similarity"
        metric_name = "l2" if self.metric == "l2" else "ip"

        result: List[Dict] = []
        for rank, (idx, score) in enumerate(pairs):
            result.append(
                {
                    "idx": int(idx),
                    "raw": vecs[rank],
                    "kind": kind,
                    "metric": metric_name,
                    "score": float(score),
                    "meta": self.meta_by_id.get(int(idx)),
                    "rank": rank,
                }
            )
        return result

    # -----------------------------
    # Query API (compatible)
    # -----------------------------
    def retrieve(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict] = None,
        oversample: int = 4,
    ) -> List[Dict]:
        assert self.index is not None

        if top_k <= 0 or int(self.index.ntotal) == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"query dimension mismatch: expected {self.dim}, got {q.shape[1]}")
        q = np.ascontiguousarray(q)

        ntotal = int(self.index.ntotal)
        upper_id = self._extract_upper_id(filters)
        exclude = self._extract_exclude(filters)
        allow = self._extract_allow(filters)

        k = min(max(1, top_k) * max(1, int(oversample)), ntotal)
        selected: List[Tuple[int, float]] = []

        while True:
            D, I = self._search_once(q, k=k, upper_id=upper_id)
            selected = self._post_filter(I[0], D[0], top_k=top_k, upper_id=upper_id, exclude=exclude, allow=allow)

            if len(selected) >= top_k or k >= ntotal:
                break
            k = min(k * 2, ntotal)

        return self._to_result(selected[:top_k])

    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
        oversample: int = 4,
    ) -> List[List[Dict]]:
        assert self.index is not None

        Q = self._as_2d_float32(query_matrix)
        B = int(Q.shape[0])
        if top_k <= 0 or B == 0 or int(self.index.ntotal) == 0:
            return [[] for _ in range(B)]

        if filters_list is None:
            per_query: List[Optional[Dict]] = [None] * B
        elif len(filters_list) == B:
            per_query = list(filters_list)
        elif len(filters_list) == 1:
            per_query = [filters_list[0]] * B
        else:
            raise ValueError("filters_list must be None, length 1, or match batch size")

        ntotal = int(self.index.ntotal)
        k = min(max(1, top_k) * max(1, int(oversample)), ntotal)

        selected_per_query: List[List[Tuple[int, float]]] = [[] for _ in range(B)]
        done = [False] * B

        upper_ids = [self._extract_upper_id(f) for f in per_query]
        excludes = [self._extract_exclude(f) for f in per_query]
        allows = [self._extract_allow(f) for f in per_query]

        while True:
            all_done = True
            for b in range(B):
                if done[b]:
                    continue

                q = Q[b : b + 1, :]
                D, I = self._search_once(q, k=k, upper_id=upper_ids[b])
                cur = self._post_filter(
                    I[0],
                    D[0],
                    top_k=top_k,
                    upper_id=upper_ids[b],
                    exclude=excludes[b],
                    allow=allows[b],
                )
                selected_per_query[b] = cur

                if len(cur) >= top_k or k >= ntotal:
                    done[b] = True
                else:
                    all_done = False

            if all(done) or all_done or k >= ntotal:
                break
            k = min(k * 2, ntotal)

        results: List[List[Dict]] = []
        for b in range(B):
            results.append(self._to_result(selected_per_query[b][:top_k]))
        return results

    # -----------------------------
    # Reconstruction
    # -----------------------------
    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("Index not built")

        ids_i64 = np.asarray(ids, dtype=np.int64)
        out: List[np.ndarray] = []
        for i in ids_i64.tolist():
            v = self.index.reconstruct(int(i))
            out.append(np.asarray(v, dtype=np.float32))
        if len(out) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(out, axis=0)

    def _reconstruct_many(self, ids: np.ndarray) -> Dict[int, np.ndarray]:
        if ids.size == 0:
            return {}
        unique_ids = np.unique(np.asarray(ids, dtype=np.int64))
        vecs = self._reconstruct(unique_ids)
        return {int(i): vecs[j] for j, i in enumerate(unique_ids.tolist())}


class FaissRetrieval(FaissRetrievalV2):
    """Backward-compatible alias for projects expecting class name FaissRetrieval."""

