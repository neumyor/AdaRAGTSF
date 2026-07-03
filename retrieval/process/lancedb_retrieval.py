from __future__ import annotations

import tempfile
import uuid
from typing import Dict, List, Optional, Tuple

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

try:
    import pyarrow as pa  # type: ignore

    _has_pyarrow = True
except Exception:
    pa = None  # type: ignore
    _has_pyarrow = False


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
            "batch_search": "exact",
            "defer_table_writes": True,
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
        self.batch_search = str(cfg.get("batch_search", "exact") or "exact").lower()
        if self.batch_search not in {"exact", "lancedb"}:
            raise ValueError("LanceDBRetrieval batch_search must be one of {'exact', 'lancedb'}")
        self.defer_table_writes = bool(cfg.get("defer_table_writes", True))
        self.uri = str(cfg.get("uri") or tempfile.mkdtemp(prefix="raflib_lancedb_"))
        self.table_name = str(cfg.get("table_name") or f"vectors_{uuid.uuid4().hex}")

        self.dim = 0
        self.ntotal = 0
        self.db = lancedb.connect(self.uri)
        self.table = None
        self.meta_by_id: Dict[int, Dict] = {}
        self._corpus_timestamps: List[int] = []
        self._vector_chunks: List[np.ndarray] = []
        self._vectors_cache: Optional[np.ndarray] = None
        self._table_rows_written = 0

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
        self._vector_chunks = []
        self._vectors_cache = None
        self.table = None
        self._table_rows_written = 0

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

        self._vector_chunks.append(vectors_np.copy())
        self._vectors_cache = None
        for local_i in range(n):
            idx = int(self.ntotal + local_i)
            doc = dict(meta[local_i]) if meta is not None and meta[local_i] is not None else {}
            timestamp = int(doc.get("timestamp", -1)) if doc.get("timestamp") is not None else -1
            self.meta_by_id[idx] = doc
            self._corpus_timestamps.append(timestamp)
        self.ntotal += n
        if not self.defer_table_writes:
            self._flush_table()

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

    def _vectors(self) -> np.ndarray:
        if self._vectors_cache is None:
            if not self._vector_chunks:
                self._vectors_cache = np.empty((0, self.dim), dtype=np.float32)
            else:
                self._vectors_cache = np.ascontiguousarray(np.concatenate(self._vector_chunks, axis=0), dtype=np.float32)
        return self._vectors_cache

    def _table_data(self, start: int, end: int):
        vectors = self._vectors()[start:end]
        ids = np.arange(start, end, dtype=np.int64)
        timestamps = np.asarray(self._corpus_timestamps[start:end], dtype=np.int64)
        if _has_pyarrow:
            flat = pa.array(vectors.reshape(-1), type=pa.float32())
            vector_col = pa.FixedSizeListArray.from_arrays(flat, self.dim)
            return pa.table(
                {
                    "id": pa.array(ids),
                    "timestamp": pa.array(timestamps),
                    "vector": vector_col,
                }
            )
        return [
            {
                "id": int(ids[i]),
                "timestamp": int(timestamps[i]),
                "vector": vectors[i].astype(np.float32, copy=False).tolist(),
            }
            for i in range(end - start)
        ]

    def _flush_table(self) -> None:
        if self.ntotal <= self._table_rows_written:
            return

        data = self._table_data(self._table_rows_written, self.ntotal)
        if self.table is None:
            self.table = self.db.create_table(self.table_name, data=data, mode="overwrite")
        else:
            self.table.add(data)
        self._table_rows_written = self.ntotal

    def retrieve(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict] = None,
        oversample: Optional[int] = None,
    ) -> List[Dict]:
        if self.ntotal == 0:
            return []
        self._flush_table()
        if self.table is None:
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
        if self.ntotal > 0:
            self._flush_table()
        if self.batch_search == "lancedb":
            return [
                self.retrieve(q[i], top_k=top_k, filters=per_query[i], oversample=oversample)
                for i in range(int(q.shape[0]))
            ]
        return self._retrieve_batch_exact(q, top_k=top_k, filters_list=per_query)

    @staticmethod
    def _extract_int_set(filters: Optional[Dict], key: str) -> Optional[set[int]]:
        if not filters or filters.get(key) is None:
            return None
        return set(int(v) for v in filters[key])

    def _candidate_mask(self, filters: Optional[Dict]) -> np.ndarray:
        mask = np.ones(self.ntotal, dtype=bool)
        if filters:
            query_timestamp = filters.get("query_timestamp")
            if self.strict_timestamp_filter and query_timestamp is not None:
                ts = np.asarray(self._corpus_timestamps, dtype=np.int64)
                mask &= (ts >= 0) & (ts < int(query_timestamp))

            allow = self._extract_int_set(filters, "allow_indices")
            if allow is not None:
                allow_mask = np.zeros(self.ntotal, dtype=bool)
                valid_allow = [idx for idx in allow if 0 <= idx < self.ntotal]
                if valid_allow:
                    allow_mask[np.asarray(valid_allow, dtype=np.int64)] = True
                mask &= allow_mask

            exclude = self._extract_int_set(filters, "exclude_indices")
            if exclude:
                valid_exclude = [idx for idx in exclude if 0 <= idx < self.ntotal]
                if valid_exclude:
                    mask[np.asarray(valid_exclude, dtype=np.int64)] = False
        return mask

    def _score_matrix(self, queries: np.ndarray, vectors: np.ndarray) -> Tuple[np.ndarray, bool]:
        if self.metric == "cosine":
            q_norm = np.linalg.norm(queries, axis=1, keepdims=True)
            v_norm = np.linalg.norm(vectors, axis=1, keepdims=True).T
            denom = np.clip(q_norm * v_norm, 1e-12, None)
            return (1.0 - (queries @ vectors.T) / denom).astype(np.float32, copy=False), True

        q2 = np.sum(queries * queries, axis=1, keepdims=True)
        v2 = np.sum(vectors * vectors, axis=1, keepdims=True).T
        scores = q2 + v2 - 2.0 * (queries @ vectors.T)
        return np.maximum(scores, 0.0).astype(np.float32, copy=False), True

    def _retrieve_batch_exact(
        self,
        query_matrix: np.ndarray,
        top_k: int,
        filters_list: List[Optional[Dict]],
    ) -> List[List[Dict]]:
        if self.ntotal == 0 or top_k <= 0:
            return [[] for _ in range(int(query_matrix.shape[0]))]

        vectors = self._vectors()
        scores, lower_is_better = self._score_matrix(query_matrix, vectors)
        out: List[List[Dict]] = []
        k = max(1, int(top_k))
        metric_name = "l2" if self.metric == "l2" else "cosine"

        for row_idx, filters in enumerate(filters_list):
            mask = self._candidate_mask(filters)
            candidate_ids = np.flatnonzero(mask)
            if candidate_ids.size == 0:
                out.append([])
                continue

            candidate_scores = scores[row_idx, candidate_ids]
            take_k = min(k, int(candidate_ids.size))
            if lower_is_better:
                part = np.argpartition(candidate_scores, kth=take_k - 1)[:take_k]
                order = part[np.argsort(candidate_scores[part])]
            else:
                part = np.argpartition(-candidate_scores, kth=take_k - 1)[:take_k]
                order = part[np.argsort(-candidate_scores[part])]

            rows: List[Dict] = []
            for rank, pos in enumerate(order.tolist()):
                idx = int(candidate_ids[pos])
                raw = vectors[idx].copy() if self.return_raw else None
                rows.append(
                    {
                        "idx": idx,
                        "raw": raw,
                        "kind": "distance",
                        "metric": metric_name,
                        "score": float(candidate_scores[pos]),
                        "meta": self.meta_by_id.get(idx),
                        "rank": rank,
                    }
                )
            out.append(rows)
        return out
