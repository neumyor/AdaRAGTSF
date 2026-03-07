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


class FaissRetrievalV3(IRetrievalProcess):
    """
    FAISS retrieval v3 (throughput-first):
    - Supports optional FAISS index types: flat / hnsw_flat / ivf_flat / ivf_pq
    - Ignores causal constraints and all filter conditions
    - Uses direct batch search for maximum speed
    - Keeps output shape compatible with previous versions

    Notes
    -----
    - metric: "l2" or "ip".
    - IDs are implicit row indices from the underlying FAISS index: [0, 1, 2, ...].
    - For best performance in top-k precompute, keep params["return_raw"] = False.
    - `params["index"]` controls index type (default: "flat").
    """

    DEFAULT_METRIC = "l2"
    DEFAULT_INDEX = "flat"

    def __init__(self, params: Optional[Dict] = None) -> None:
        if not _has_faiss:
            raise ImportError("faiss is required for FaissRetrievalV3")

        normalized_params = {"index": self.DEFAULT_INDEX, "return_raw": False}
        if params:
            normalized_params.update(params)

        self.index = None
        self.metric = self.DEFAULT_METRIC
        self.params: Dict = normalized_params
        self.dim = 0
        self.ntotal = 0
        self.meta: List[Dict] = []
        self.return_raw = bool(self.params.get("return_raw", False))
        self.index_name = str(self.params.get("index", self.DEFAULT_INDEX)).lower()
        self._ivf_nprobe = int(self.params.get("nprobe", 32))
        self._fallback_flat = bool(self.params.get("fallback_to_flat", True))
        self._pending_vectors: List[np.ndarray] = []
        self._pending_meta: List[Dict] = []

    # -----------------------------
    # Index construction helpers
    # -----------------------------
    def _make_flat(self):
        if self.metric == "l2":
            return faiss.IndexFlatL2(self.dim)
        if self.metric == "ip":
            return faiss.IndexFlatIP(self.dim)
        raise ValueError(f"Unsupported metric '{self.metric}', expected 'l2' or 'ip'")

    def _make_hnsw_flat(self):
        hnsw_m = int(self.params.get("hnsw_m", 32))
        index = faiss.IndexHNSWFlat(self.dim, hnsw_m)
        if self.metric == "ip":
            index.metric_type = faiss.METRIC_INNER_PRODUCT
        ef_construction = self.params.get("ef_construction")
        ef_search = self.params.get("ef_search")
        if ef_construction is not None:
            index.hnsw.efConstruction = int(ef_construction)
        if ef_search is not None:
            index.hnsw.efSearch = int(ef_search)
        return index

    def _make_ivf_flat(self):
        nlist = int(self.params.get("nlist", 1024))
        quantizer = self._make_flat()
        metric_type = faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, metric_type)
        index.nprobe = max(1, self._ivf_nprobe)
        return index

    def _make_ivf_pq(self):
        nlist = int(self.params.get("nlist", 1024))
        pq_m = int(self.params.get("pq_m", 8))
        pq_nbits = int(self.params.get("pq_nbits", 8))
        metric_type = faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        quantizer = self._make_flat()
        index = faiss.IndexIVFPQ(quantizer, self.dim, nlist, pq_m, pq_nbits, metric_type)
        index.nprobe = max(1, self._ivf_nprobe)
        return index

    def _build_index_by_name(self, index_name: str):
        name = str(index_name or "flat").lower()
        if name == "flat":
            return self._make_flat()
        if name in ("hnsw", "hnsw_flat"):
            return self._make_hnsw_flat()
        if name in ("ivf", "ivf_flat"):
            return self._make_ivf_flat()
        if name in ("ivf_pq", "ivfpq"):
            return self._make_ivf_pq()
        raise ValueError(
            f"Unsupported index '{name}', expected one of: flat, hnsw_flat, ivf_flat, ivf_pq"
        )

    def _needs_training(self) -> bool:
        return bool(self.index is not None and hasattr(self.index, "is_trained") and not bool(self.index.is_trained))

    def _required_train_points(self) -> int:
        if self.index_name in ("ivf", "ivf_flat", "ivf_pq", "ivfpq"):
            nlist = int(self.params.get("nlist", 1024))
            min_points = int(self.params.get("train_min_points", nlist))
            return max(1, min_points)
        return 1

    def _append_pending(self, vectors: np.ndarray, meta: Optional[List[Dict]]) -> None:
        self._pending_vectors.append(vectors)
        if meta is not None:
            self._pending_meta.extend(meta)

    def _flush_pending(self, force: bool = False) -> None:
        if self.index is None or len(self._pending_vectors) == 0:
            return

        total_pending = int(sum(int(v.shape[0]) for v in self._pending_vectors))
        if not force and total_pending < self._required_train_points() and self._needs_training():
            return

        vectors = np.concatenate(self._pending_vectors, axis=0)
        pending_meta: Optional[List[Dict]] = self._pending_meta if len(self._pending_meta) == vectors.shape[0] else None

        self._pending_vectors = []
        self._pending_meta = []

        if self._needs_training():
            try:
                self.index.train(vectors)
            except Exception as exc:
                if not self._fallback_flat:
                    raise RuntimeError(
                        f"Failed to train FAISS index '{self.index_name}'. Disable this index or enable fallback_to_flat."
                    ) from exc
                self.index = self._make_flat()
                self.index_name = "flat"
                self._configure_search_params()

        self.index.add(vectors)
        self.ntotal += int(vectors.shape[0])
        if pending_meta is not None:
            self.meta.extend(pending_meta)

    def _ensure_ready_for_search(self) -> None:
        if self.index is None:
            raise RuntimeError("Index not built")
        self._flush_pending(force=True)
        self._configure_search_params()

    def _configure_search_params(self) -> None:
        if self.index is None:
            return
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = max(1, int(self.params.get("nprobe", self._ivf_nprobe)))
        if hasattr(self.index, "hnsw") and self.params.get("ef_search") is not None:
            self.index.hnsw.efSearch = int(self.params.get("ef_search"))

    # -----------------------------
    # Build API
    # -----------------------------
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        self.begin_index(dim=int(vectors_np.shape[1]), metric=self.metric or "l2", params=self.params)
        self.add(vectors_np, meta)

    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        normalized_params = {"index": self.DEFAULT_INDEX, "return_raw": False}
        if params:
            normalized_params.update(params)

        self.dim = int(dim)
        self.metric = str(metric or self.DEFAULT_METRIC).lower()
        self.params = normalized_params
        self.return_raw = bool(self.params.get("return_raw", False))
        self.index_name = str(self.params.get("index", self.DEFAULT_INDEX)).lower()
        self._ivf_nprobe = int(self.params.get("nprobe", 32))
        self._fallback_flat = bool(self.params.get("fallback_to_flat", True))
        self.ntotal = 0
        self.meta = []
        self._pending_vectors = []
        self._pending_meta = []
        self.index = self._build_index_by_name(self.index_name)
        self._configure_search_params()

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")

        vectors_np = self._as_2d_float32(vectors)
        n = int(vectors_np.shape[0])
        if n == 0:
            return

        if meta is not None and len(meta) != n:
            raise ValueError(f"meta length ({len(meta)}) must match vectors rows ({n})")

        if self._needs_training():
            self._append_pending(vectors_np, meta)
            self._flush_pending(force=False)
            return

        self.index.add(vectors_np)
        self.ntotal += n
        if meta is not None:
            self.meta.extend(meta)

    # -----------------------------
    # Query helpers
    # -----------------------------
    @staticmethod
    def _as_2d_float32(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape={arr.shape}")
        return np.ascontiguousarray(arr)

    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("Index not built")

        ids_i64 = np.asarray(ids, dtype=np.int64)
        out: List[np.ndarray] = []
        for i in ids_i64.tolist():
            out.append(np.asarray(self.index.reconstruct(int(i)), dtype=np.float32))
        if len(out) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(out, axis=0)

    def _build_results(
        self,
        idx_row: np.ndarray,
        score_row: np.ndarray,
        top_k: int,
        kind: str,
        metric_name: str,
        vec_lookup: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[Dict]:
        out: List[Dict] = []
        for rank, (i, s) in enumerate(zip(idx_row.tolist(), score_row.tolist())):
            ii = int(i)
            if ii < 0:
                continue
            if len(out) >= top_k:
                break

            item = {
                "idx": ii,
                "raw": None if vec_lookup is None else vec_lookup.get(ii),
                "kind": kind,
                "metric": metric_name,
                "score": float(s),
                "meta": self.meta[ii] if 0 <= ii < len(self.meta) else None,
                "rank": len(out),
            }
            out.append(item)
        return out

    # -----------------------------
    # Query API (filters ignored)
    # -----------------------------
    def retrieve(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict] = None,
        oversample: int = 4,
    ) -> List[Dict]:
        del filters
        del oversample

        self._ensure_ready_for_search()
        if top_k <= 0 or self.ntotal == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"query dimension mismatch: expected {self.dim}, got {q.shape[1]}")
        q = np.ascontiguousarray(q)

        k = min(int(top_k), self.ntotal)
        D, I = self.index.search(q, k)

        kind = "distance" if self.metric == "l2" else "similarity"
        metric_name = "l2" if self.metric == "l2" else "ip"

        if not self.return_raw:
            return self._build_results(I[0], D[0], top_k=k, kind=kind, metric_name=metric_name)

        ids = I[0][I[0] >= 0].astype(np.int64, copy=False)
        vecs = self._reconstruct(ids)
        lookup = {int(i): vecs[j] for j, i in enumerate(ids.tolist())}
        return self._build_results(I[0], D[0], top_k=k, kind=kind, metric_name=metric_name, vec_lookup=lookup)

    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
        oversample: int = 4,
    ) -> List[List[Dict]]:
        del filters_list
        del oversample

        self._ensure_ready_for_search()

        Q = self._as_2d_float32(query_matrix)
        B = int(Q.shape[0])
        if top_k <= 0 or B == 0 or self.ntotal == 0:
            return [[] for _ in range(B)]

        k = min(int(top_k), self.ntotal)
        D, I = self.index.search(Q, k)

        kind = "distance" if self.metric == "l2" else "similarity"
        metric_name = "l2" if self.metric == "l2" else "ip"

        vec_lookup: Optional[Dict[int, np.ndarray]] = None
        if self.return_raw:
            flat_ids = I[I >= 0].astype(np.int64, copy=False)
            if flat_ids.size > 0:
                unique_ids = np.unique(flat_ids)
                unique_vecs = self._reconstruct(unique_ids)
                vec_lookup = {int(i): unique_vecs[j] for j, i in enumerate(unique_ids.tolist())}

        results: List[List[Dict]] = []
        for b in range(B):
            results.append(
                self._build_results(
                    I[b],
                    D[b],
                    top_k=k,
                    kind=kind,
                    metric_name=metric_name,
                    vec_lookup=vec_lookup,
                )
            )
        return results


class FaissRetrieval(FaissRetrievalV3):
    """Optional alias for projects that want v3 behavior under FaissRetrieval name."""
