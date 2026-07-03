from __future__ import annotations

import tempfile
import uuid
from typing import Dict, List, Optional

import numpy as np

from contracts.retrieval import IRetrievalProcess

try:
    import lancedb  # type: ignore

    _has_lancedb = True
    _lancedb_import_error: Optional[Exception] = None
except Exception as exc:
    lancedb = None  # type: ignore
    _has_lancedb = False
    _lancedb_import_error = exc


class LanceDBRetrieval(IRetrievalProcess):
    """LanceDB vector retrieval backend with timestamp-causal filtering."""

    def __init__(self, params: Optional[Dict] = None) -> None:
        if not _has_lancedb:
            raise ImportError("lancedb is required for LanceDBRetrieval") from _lancedb_import_error

        cfg = {
            "uri": "",
            "table_name": "",
            "metric": "l2",
            "strict_timestamp_filter": True,
            "return_raw": False,
            "oversample": 4,
        }
        if params:
            cfg.update(params)

        self.params = cfg
        self.metric = str(cfg.get("metric", "l2") or "l2").lower()
        if self.metric not in {"l2", "cosine"}:
            raise ValueError("LanceDBRetrieval supports metric in {'l2', 'cosine'}")

        self.strict_timestamp_filter = bool(cfg.get("strict_timestamp_filter", True))
        self.return_raw = bool(cfg.get("return_raw", False))
        self.oversample = max(1, int(cfg.get("oversample", 4)))
        self.uri = str(cfg.get("uri") or tempfile.mkdtemp(prefix="raflib_lancedb_"))
        self.table_name = str(cfg.get("table_name") or f"vectors_{uuid.uuid4().hex}")

        self.dim = 0
        self.ntotal = 0
        self.db = lancedb.connect(self.uri)
        self.table = None
        self.meta_by_id: Dict[int, Dict] = {}
        self._corpus_timestamps: List[int] = []

    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        if params:
            merged = dict(self.params)
            merged.update(params)
            self.__init__(merged)
        self.dim = int(dim)
        self.metric = str(metric or self.metric or "l2").lower()
        self.ntotal = 0
        self.meta_by_id = {}
        self._corpus_timestamps = []
        self.table = None

    @staticmethod
    def _as_2d_float32(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape={arr.shape}")
        return np.ascontiguousarray(arr)

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        self.begin_index(dim=int(vectors_np.shape[1]), metric=self.metric, params=self.params)
        self.add(vectors_np, meta)

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        n = int(vectors_np.shape[0])
        if n == 0:
            return
        if self.dim <= 0:
            self.dim = int(vectors_np.shape[1])
        if vectors_np.shape[1] != self.dim:
            raise ValueError(f"Vector dim mismatch: expected {self.dim}, got {vectors_np.shape[1]}")

        if meta is not None and len(meta) != n:
            raise ValueError(f"meta length ({len(meta)}) must match vector rows ({n})")

        rows = []
        for local_i in range(n):
            idx = int(self.ntotal + local_i)
            doc = dict(meta[local_i]) if meta is not None and meta[local_i] is not None else {}
            timestamp = int(doc.get("timestamp", -1)) if doc.get("timestamp") is not None else -1
            self.meta_by_id[idx] = doc
            self._corpus_timestamps.append(timestamp)
            rows.append(
                {
                    "id": idx,
                    "timestamp": timestamp,
                    "vector": vectors_np[local_i].astype(np.float32, copy=False).tolist(),
                }
            )

        if self.table is None:
            self.table = self.db.create_table(self.table_name, data=rows, mode="overwrite")
        else:
            self.table.add(rows)
        self.ntotal += n

    @staticmethod
    def _normalize_filters_list(
        filters_list: Optional[List[Optional[Dict]]],
        batch_size: int,
    ) -> List[Optional[Dict]]:
        if filters_list is None:
            return [None] * batch_size
        if len(filters_list) == batch_size:
            return list(filters_list)
        if len(filters_list) == 1:
            return [filters_list[0]] * batch_size
        raise ValueError("filters_list must be None, length 1, or match batch size")

    @staticmethod
    def _int_set(values) -> set[int]:
        if not values:
            return set()
        return set(int(v) for v in values)

    def _where_clause(self, filters: Optional[Dict]) -> Optional[str]:
        if not filters:
            return None

        clauses: List[str] = []
        query_timestamp = filters.get("query_timestamp")
        if self.strict_timestamp_filter and query_timestamp is not None:
            clauses.append(f"timestamp < {int(query_timestamp)}")

        allow = sorted(self._int_set(filters.get("allow_indices")))
        if allow:
            clauses.append("id IN (" + ", ".join(str(v) for v in allow) + ")")

        exclude = sorted(self._int_set(filters.get("exclude_indices")))
        if exclude:
            clauses.append("id NOT IN (" + ", ".join(str(v) for v in exclude) + ")")

        return " AND ".join(clauses) if clauses else None

    def retrieve(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict] = None,
        oversample: Optional[int] = None,
    ) -> List[Dict]:
        if self.table is None or self.ntotal == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        limit = max(1, int(top_k)) * max(1, int(oversample or self.oversample))
        search = self.table.search(q).limit(limit)
        where = self._where_clause(filters)
        if where:
            search = search.where(where)
        rows = search.to_list()

        out: List[Dict] = []
        metric_name = "l2" if self.metric == "l2" else "cosine"
        for rank, row in enumerate(rows):
            idx = int(row["id"])
            raw = np.asarray(row["vector"], dtype=np.float32) if self.return_raw else None
            out.append(
                {
                    "idx": idx,
                    "raw": raw,
                    "kind": "distance",
                    "metric": metric_name,
                    "score": float(row.get("_distance", 0.0)),
                    "meta": self.meta_by_id.get(idx),
                    "rank": rank,
                }
            )
            if len(out) >= int(top_k):
                break
        return out

    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
        oversample: Optional[int] = None,
    ) -> List[List[Dict]]:
        q = self._as_2d_float32(query_matrix)
        per_query = self._normalize_filters_list(filters_list, int(q.shape[0]))
        return [
            self.retrieve(q[i], top_k=top_k, filters=per_query[i], oversample=oversample)
            for i in range(int(q.shape[0]))
        ]
