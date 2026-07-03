from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
import threading

import numpy as np

from contracts.retrieval import IRetrievalProcess

try:
    import faiss  # type: ignore

    _has_faiss = True
except Exception:
    faiss = None  # type: ignore
    _has_faiss = False


class FaissRetrievalV4(IRetrievalProcess):
    """
    FAISS retrieval v4 (rolling temporal window indexing):
    - Stores corpus vectors in rolling temporal blocks.
    - For a query in block n, only searches blocks [0, n-1] to guarantee no future leakage.
    - Parallelizes cross-block search with ThreadPoolExecutor.
    - Merges per-block search outputs into global top-k results.

    Parameters (via `params`):
    - block_size: int, vectors per temporal block (default: 100000)
    - index: str, "flat" | "hnsw_flat" | "ivf_flat" | "ivf_pq" (default: "flat")
    - nlist: int, IVF list count for ivf_flat (default: 1024)
    - nprobe: int, IVF nprobe (default: 32)
    - m_pq: int, IVF-PQ code count (default: 16)
    - nbits_pq: int, IVF-PQ bits/code (default: 8)
    - hnsw_m: int, HNSW graph degree (default: 32)
    - hnsw_ef_search: int, HNSW efSearch (default: 64)
    - hnsw_ef_construction: int, HNSW efConstruction (default: 200)
    - train_min_points: int, min train points for IVF (default: nlist)
    - fallback_to_flat: bool, fallback when IVF training fails (default: True)
    - strict_history_only: bool, only search blocks strictly before query block (default: True)
    - preload_blocks: int, warm up latest N eligible blocks before search (default: 1)
    - strict_timestamp_filter: bool, enforce corpus_timestamp < query_timestamp in post-filter (default: True)
    - max_workers: int, thread workers for parallel block search (default: 8)
    - min_parallel_blocks: int, enable threading when block count >= this value (default: 2)
    - persistent_executor: bool, reuse one ThreadPoolExecutor across searches (default: True)
    - faiss_omp_threads: int, FAISS CPU threads during v4 search (default: 1)
    - use_gpu: bool, build/search block indices on GPU when available (default: False)
    - gpu_devices: List[int], CUDA device ids for block placement (default: [0])
    - gpu_use_float16: bool, enable FP16 on GPU FAISS indices (default: False)
    - gpu_fallback_to_cpu: bool, fallback to CPU index when GPU conversion fails (default: True)
    - return_raw: bool, include reconstructed vectors in result["raw"] (default: False)

    Notes
    -----
    - metric: "l2" or "ip".
    - Query block id can be inferred from filters (causal/time-based fields) or explicitly
      provided with filters["query_block_id"].
    - If a query has no causal hint, v4 searches all available blocks.
    """

    DEFAULT_BLOCK_SIZE = 100000

    def __init__(self, params: Optional[Dict] = None) -> None:
        if not _has_faiss:
            raise ImportError("faiss is required for FaissRetrievalV4")

        cfg = {
            "block_size": self.DEFAULT_BLOCK_SIZE,
            "index": "flat",
            "nlist": 1024,
            "nprobe": 32,
            "m_pq": 16,
            "nbits_pq": 8,
            "hnsw_m": 32,
            "hnsw_ef_search": 64,
            "hnsw_ef_construction": 200,
            "fallback_to_flat": True,
            "strict_history_only": True,
            "preload_blocks": 1,
            "strict_timestamp_filter": True,
            "max_workers": 8,
            "min_parallel_blocks": 2,
            "persistent_executor": True,
            "faiss_omp_threads": 1,
            "use_gpu": False,
            "gpu_devices": [0],
            "gpu_use_float16": False,
            "gpu_fallback_to_cpu": True,
            "return_raw": False,
        }
        if params:
            cfg.update(params)

        self.params: Dict = cfg
        self.metric = "l2"
        self.dim = 0
        self.ntotal = 0

        self.block_size = max(1, int(self.params.get("block_size", self.DEFAULT_BLOCK_SIZE)))
        self.index_name = str(self.params.get("index", "flat")).lower()
        self.nlist = max(1, int(self.params.get("nlist", 1024)))
        self.nprobe = max(1, int(self.params.get("nprobe", 32)))
        self.m_pq = max(1, int(self.params.get("m_pq", 16)))
        self.nbits_pq = max(1, int(self.params.get("nbits_pq", 8)))
        self.hnsw_m = max(2, int(self.params.get("hnsw_m", 32)))
        self.hnsw_ef_search = max(1, int(self.params.get("hnsw_ef_search", 64)))
        self.hnsw_ef_construction = max(1, int(self.params.get("hnsw_ef_construction", 200)))
        self.train_min_points = max(1, int(self.params.get("train_min_points", self.nlist)))
        self.fallback_to_flat = bool(self.params.get("fallback_to_flat", True))
        self.strict_history_only = bool(self.params.get("strict_history_only", True))
        self.preload_blocks = max(0, int(self.params.get("preload_blocks", 1)))
        self.strict_timestamp_filter = bool(self.params.get("strict_timestamp_filter", True))
        self.max_workers = max(1, int(self.params.get("max_workers", 8)))
        self.min_parallel_blocks = max(1, int(self.params.get("min_parallel_blocks", 2)))
        self.persistent_executor = bool(self.params.get("persistent_executor", True))
        self.faiss_omp_threads = max(1, int(self.params.get("faiss_omp_threads", 1)))
        self.use_gpu = bool(self.params.get("use_gpu", False))
        self.gpu_devices = self._normalize_gpu_devices(self.params.get("gpu_devices", [0]))
        self.gpu_use_float16 = bool(self.params.get("gpu_use_float16", False))
        self.gpu_fallback_to_cpu = bool(self.params.get("gpu_fallback_to_cpu", True))
        self.return_raw = bool(self.params.get("return_raw", False))

        self._pending_vectors: List[np.ndarray] = []
        self._pending_total = 0
        self._built_count = 0

        self._block_indices: List = []
        self._block_starts: List[int] = []
        self._block_sizes: List[int] = []
        self._block_devices: List[int] = []

        self.meta_by_id: Dict[int, Dict] = {}
        self._corpus_end_times: List[Tuple] = []
        self._corpus_timestamps: List[int] = []

        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_workers = 0
        self._executor_lock = threading.Lock()

        self._gpu_enabled = False
        self._gpu_resources: Dict[int, object] = {}
        self._gpu_cloner_options = None
        self._init_gpu_runtime()

    @staticmethod
    def _normalize_gpu_devices(devices) -> List[int]:
        if devices is None:
            return [0]
        if isinstance(devices, int):
            return [int(devices)]
        if isinstance(devices, (list, tuple)):
            out = [int(d) for d in devices if str(d).strip() != ""]
            return out if out else [0]
        return [0]

    def _init_gpu_runtime(self) -> None:
        self._gpu_enabled = False
        self._gpu_resources = {}
        self._gpu_cloner_options = None

        if not self.use_gpu:
            return
        if not hasattr(faiss, "StandardGpuResources") or not hasattr(faiss, "index_cpu_to_gpu"):
            return

        gpu_count = 0
        if hasattr(faiss, "get_num_gpus"):
            try:
                gpu_count = int(faiss.get_num_gpus())
            except Exception:
                gpu_count = 0
        if gpu_count <= 0:
            return

        valid_devices = [d for d in self.gpu_devices if 0 <= int(d) < gpu_count]
        if not valid_devices:
            return

        self.gpu_devices = valid_devices
        for dev in self.gpu_devices:
            self._gpu_resources[int(dev)] = faiss.StandardGpuResources()

        if hasattr(faiss, "GpuClonerOptions"):
            co = faiss.GpuClonerOptions()
            co.useFloat16 = bool(self.gpu_use_float16)
            self._gpu_cloner_options = co

        self._gpu_enabled = True

    def _to_device_index(self, cpu_index, block_id: int):
        if not self._gpu_enabled:
            return cpu_index, -1

        dev = int(self.gpu_devices[int(block_id) % len(self.gpu_devices)])
        res = self._gpu_resources.get(dev)
        if res is None:
            return cpu_index, -1

        try:
            if self._gpu_cloner_options is not None:
                gpu_index = faiss.index_cpu_to_gpu(res, dev, cpu_index, self._gpu_cloner_options)
            else:
                gpu_index = faiss.index_cpu_to_gpu(res, dev, cpu_index)
            return gpu_index, dev
        except Exception:
            if self.gpu_fallback_to_cpu:
                return cpu_index, -1
            raise

    # -----------------------------
    # Build API
    # -----------------------------
    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        self.begin_index(dim=int(vectors_np.shape[1]), metric=self.metric or "l2", params=self.params)
        self.add(vectors_np, meta)

    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        if params is not None:
            merged = dict(self.params)
            merged.update(params)
            self.params = merged

        self.dim = int(dim)
        self.metric = str(metric or "l2").lower()
        if self.metric not in ("l2", "ip"):
            raise ValueError(f"Unsupported metric '{self.metric}', expected 'l2' or 'ip'")

        self.block_size = max(1, int(self.params.get("block_size", self.DEFAULT_BLOCK_SIZE)))
        self.index_name = str(self.params.get("index", "flat")).lower()
        self.nlist = max(1, int(self.params.get("nlist", 1024)))
        self.nprobe = max(1, int(self.params.get("nprobe", 32)))
        self.m_pq = max(1, int(self.params.get("m_pq", 16)))
        self.nbits_pq = max(1, int(self.params.get("nbits_pq", 8)))
        self.hnsw_m = max(2, int(self.params.get("hnsw_m", 32)))
        self.hnsw_ef_search = max(1, int(self.params.get("hnsw_ef_search", 64)))
        self.hnsw_ef_construction = max(1, int(self.params.get("hnsw_ef_construction", 200)))
        self.train_min_points = max(1, int(self.params.get("train_min_points", self.nlist)))
        self.fallback_to_flat = bool(self.params.get("fallback_to_flat", True))
        self.strict_history_only = bool(self.params.get("strict_history_only", True))
        self.preload_blocks = max(0, int(self.params.get("preload_blocks", 1)))
        self.strict_timestamp_filter = bool(self.params.get("strict_timestamp_filter", True))
        self.max_workers = max(1, int(self.params.get("max_workers", 8)))
        self.min_parallel_blocks = max(1, int(self.params.get("min_parallel_blocks", 2)))
        self.persistent_executor = bool(self.params.get("persistent_executor", True))
        self.faiss_omp_threads = max(1, int(self.params.get("faiss_omp_threads", 1)))
        self.use_gpu = bool(self.params.get("use_gpu", False))
        self.gpu_devices = self._normalize_gpu_devices(self.params.get("gpu_devices", [0]))
        self.gpu_use_float16 = bool(self.params.get("gpu_use_float16", False))
        self.gpu_fallback_to_cpu = bool(self.params.get("gpu_fallback_to_cpu", True))
        self.return_raw = bool(self.params.get("return_raw", False))

        self.ntotal = 0
        self._pending_vectors = []
        self._pending_total = 0
        self._built_count = 0
        self._block_indices = []
        self._block_starts = []
        self._block_sizes = []
        self._block_devices = []
        self.meta_by_id = {}
        self._corpus_end_times = []
        self._corpus_timestamps = []
        self._shutdown_executor()
        self._init_gpu_runtime()

    def __del__(self) -> None:
        self._shutdown_executor()

    def _shutdown_executor(self) -> None:
        with self._executor_lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
                self._executor_workers = 0

    def _get_executor(self, workers: int) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None or self._executor_workers != workers:
                if self._executor is not None:
                    self._executor.shutdown(wait=True)
                self._executor = ThreadPoolExecutor(max_workers=workers)
                self._executor_workers = workers
            return self._executor

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        vectors_np = self._as_2d_float32(vectors)
        n = int(vectors_np.shape[0])
        if n == 0:
            return

        ids = np.arange(self.ntotal, self.ntotal + n, dtype=np.int64)
        if meta is not None:
            if len(meta) != n:
                raise ValueError(f"meta length ({len(meta)}) must match vectors rows ({n})")
            for local_i, doc in enumerate(meta):
                self.meta_by_id[int(ids[local_i])] = doc

                ts_val = None
                if isinstance(doc, dict):
                    ts_val = doc.get("timestamp")
                if ts_val is not None:
                    self._corpus_timestamps.append(int(ts_val))
                else:
                    self._corpus_timestamps.append(-1)

                time_pair = doc.get("time_pair") if isinstance(doc, dict) else None
                if time_pair is not None and len(time_pair) > 1:
                    self._corpus_end_times.append(tuple(time_pair[1]))
                else:
                    self._corpus_end_times.append(tuple())
        else:
            self._corpus_timestamps.extend([-1] * n)
            self._corpus_end_times.extend([tuple()] * n)

        self.ntotal += n
        self._pending_vectors.append(vectors_np)
        self._pending_total += n
        self._flush_pending(force=False)

    # -----------------------------
    # Query API
    # -----------------------------
    def retrieve(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict] = None,
        oversample: int = 4,
    ) -> List[Dict]:
        out = self.retrieve_batch(
            query_matrix=np.asarray(query_vec, dtype=np.float32).reshape(1, -1),
            top_k=top_k,
            filters_list=[filters],
            oversample=oversample,
        )
        return out[0] if out else []

    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
        oversample: int = 4,
    ) -> List[List[Dict]]:
        self._ensure_ready_for_search()

        Q = self._as_2d_float32(query_matrix)
        B = int(Q.shape[0])
        if top_k <= 0 or B == 0 or self.ntotal == 0:
            return [[] for _ in range(B)]

        per_query = self._normalize_filters_list(filters_list, B)
        query_blocks = [self._extract_query_block_id(f) for f in per_query]
        query_timestamps = [self._extract_query_timestamp(f) for f in per_query]
        excludes = [self._extract_exclude(f) for f in per_query]
        allows = [self._extract_allow(f) for f in per_query]

        grouped: Dict[int, List[int]] = {}
        for b, qb in enumerate(query_blocks):
            # Normalize missing block id into a deterministic upper bound to avoid
            # mixing ambiguous queries with known-causal queries in one search group.
            group_key = int(qb) if qb is not None else len(self._block_indices)
            grouped.setdefault(group_key, []).append(b)

        selected: List[List[Tuple[int, float]]] = [[] for _ in range(B)]
        base_k = max(1, int(top_k)) * max(1, int(oversample))

        for q_block in sorted(grouped.keys()):
            batch_ids = grouped[q_block]
            block_ids = self._eligible_gallery_blocks(q_block)
            if not block_ids:
                continue

            self._preload_block_indices(block_ids)

            total_pool = int(sum(self._block_sizes[i] for i in block_ids))
            if total_pool <= 0:
                continue

            k_local = min(base_k, total_pool)
            Q_sub = Q[np.asarray(batch_ids, dtype=np.int64), :]

            D_cat, I_cat = self._search_gallery_blocks(Q_sub, block_ids, k_local)
            D_sel, I_sel = self._select_topk(D_cat, I_cat, k_local)

            for local_row, global_row in enumerate(batch_ids):
                pairs = self._post_filter(
                    idx_row=I_sel[local_row],
                    score_row=D_sel[local_row],
                    top_k=top_k,
                    exclude=excludes[global_row],
                    allow=allows[global_row],
                    query_timestamp=query_timestamps[global_row],
                    corpus_timestamps=self._corpus_timestamps,
                    strict_timestamp_filter=self.strict_timestamp_filter,
                )
                selected[global_row] = pairs

        return [self._to_result(row[:top_k]) for row in selected]

    # -----------------------------
    # Helpers: filtering and block routing
    # -----------------------------
    @staticmethod
    def _as_2d_float32(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape={arr.shape}")
        return np.ascontiguousarray(arr)

    @staticmethod
    def _normalize_filters_list(
        filters_list: Optional[List[Optional[Dict]]],
        B: int,
    ) -> List[Optional[Dict]]:
        if filters_list is None:
            return [None] * B
        if len(filters_list) == B:
            return list(filters_list)
        if len(filters_list) == 1:
            return [filters_list[0]] * B
        raise ValueError("filters_list must be None, length 1, or match batch size")

    def _extract_upper_id(self, filters: Optional[Dict]) -> Optional[int]:
        if not filters:
            return None

        if filters.get("causal_upper_id") is not None:
            return int(filters["causal_upper_id"])

        query_timestamp = filters.get("query_timestamp")
        if query_timestamp is not None:
            if len(self._corpus_timestamps) == self.ntotal and self.ntotal > 0:
                ts_arr = np.asarray(self._corpus_timestamps, dtype=np.int64)
                valid = ts_arr >= 0
                if np.any(valid):
                    valid_ts = ts_arr[valid]
                    # The causal builder guarantees monotonic timestamps; guard here for robustness.
                    if np.all(valid_ts[1:] >= valid_ts[:-1]):
                        return int(bisect_right(valid_ts.tolist(), int(query_timestamp) - 1))

        retrieval_target = str(filters.get("retrieval_target", "values"))
        if retrieval_target == "values":
            query_pair = filters.get("query_time_pair")
            if (
                query_pair is not None
                and len(query_pair) > 0
                and len(self._corpus_end_times) == self.ntotal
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
    def _extract_query_timestamp(filters: Optional[Dict]) -> Optional[int]:
        if not filters:
            return None
        ts = filters.get("query_timestamp")
        if ts is None:
            return None
        return int(ts)

    def _extract_query_block_id(self, filters: Optional[Dict]) -> Optional[int]:
        if not filters:
            return None

        explicit = filters.get("query_block_id")
        if explicit is not None:
            return max(0, int(explicit))

        upper_id = self._extract_upper_id(filters)
        if upper_id is None:
            return None
        if upper_id <= 0:
            return 0
        if upper_id >= self.ntotal:
            return len(self._block_indices)
        return max(0, (int(upper_id) - 1) // self.block_size)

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

    def _eligible_gallery_blocks(self, query_block_id: Optional[int]) -> List[int]:
        n_blocks = len(self._block_indices)
        if n_blocks == 0:
            return []

        if query_block_id is None:
            return list(range(n_blocks))

        upper = min(max(0, int(query_block_id)), n_blocks)
        if not self.strict_history_only:
            upper = min(upper + 1, n_blocks)
        return list(range(upper))

    def _preload_block_indices(self, block_ids: List[int]) -> None:
        if self.preload_blocks <= 0 or not block_ids:
            return
        # Touch latest candidate blocks to reduce first-access latency (GPU lazy init/cache).
        tail = block_ids[-self.preload_blocks :]
        for bid in tail:
            idx = self._block_indices[bid]
            try:
                _ = idx.ntotal
            except Exception:
                continue

    # -----------------------------
    # Helpers: block index construction
    # -----------------------------
    def _make_flat_index(self):
        if self.metric == "l2":
            return faiss.IndexFlatL2(self.dim)
        return faiss.IndexFlatIP(self.dim)

    def _make_ivf_flat_index(self):
        quantizer = self._make_flat_index()
        metric_type = faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist, metric_type)
        index.nprobe = self.nprobe
        return index

    def _make_hnsw_flat_index(self):
        metric_type = faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        idx = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, metric_type)
        idx.hnsw.efSearch = self.hnsw_ef_search
        idx.hnsw.efConstruction = self.hnsw_ef_construction
        return idx

    def _make_ivf_pq_index(self):
        quantizer = self._make_flat_index()
        metric_type = faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT
        index = faiss.IndexIVFPQ(quantizer, self.dim, self.nlist, self.m_pq, self.nbits_pq, metric_type)
        index.nprobe = self.nprobe
        return index

    def _build_block_index(self, vectors: np.ndarray):
        name = self.index_name
        if name == "flat":
            idx = self._make_flat_index()
            idx.add(vectors)
            return idx

        if name in ("hnsw", "hnsw_flat"):
            idx = self._make_hnsw_flat_index()
            idx.add(vectors)
            return idx

        if name in ("ivf", "ivf_flat", "ivf_pq"):
            idx = self._make_ivf_flat_index() if name in ("ivf", "ivf_flat") else self._make_ivf_pq_index()
            need_train = bool(hasattr(idx, "is_trained") and not bool(idx.is_trained))
            if need_train:
                if vectors.shape[0] < self.train_min_points:
                    if self.fallback_to_flat:
                        flat = self._make_flat_index()
                        flat.add(vectors)
                        return flat
                    raise RuntimeError(
                        f"IVF block training requires >= {self.train_min_points} points, got {vectors.shape[0]}"
                    )
                try:
                    idx.train(vectors)
                except Exception:
                    if not self.fallback_to_flat:
                        raise
                    flat = self._make_flat_index()
                    flat.add(vectors)
                    return flat
            idx.add(vectors)
            return idx

        raise ValueError(
            "Unsupported index type for v4: expected 'flat', 'hnsw_flat', 'ivf_flat', or 'ivf_pq'"
        )

    def _take_pending(self, n_take: int) -> np.ndarray:
        out: List[np.ndarray] = []
        need = int(n_take)
        while need > 0 and self._pending_vectors:
            head = self._pending_vectors[0]
            hn = int(head.shape[0])
            if hn <= need:
                out.append(head)
                self._pending_vectors.pop(0)
                need -= hn
            else:
                out.append(head[:need, :])
                self._pending_vectors[0] = head[need:, :]
                need = 0
        if need != 0:
            raise RuntimeError("Internal error while draining pending vectors")
        return np.ascontiguousarray(np.concatenate(out, axis=0), dtype=np.float32)

    def _flush_pending(self, force: bool) -> None:
        if self._pending_total <= 0:
            return

        while self._pending_total > 0:
            if not force and self._pending_total < self.block_size:
                break

            n_take = self.block_size if self._pending_total >= self.block_size else self._pending_total
            block_vecs = self._take_pending(n_take)
            block_n = int(block_vecs.shape[0])

            block_id = len(self._block_indices)
            block_index_cpu = self._build_block_index(block_vecs)
            block_index, dev = self._to_device_index(block_index_cpu, block_id)
            block_start = self._built_count

            self._block_indices.append(block_index)
            self._block_starts.append(block_start)
            self._block_sizes.append(block_n)
            self._block_devices.append(int(dev))

            self._built_count += block_n
            self._pending_total -= block_n

    def _ensure_ready_for_search(self) -> None:
        self._flush_pending(force=True)
        if self._built_count != self.ntotal:
            raise RuntimeError(f"Index build mismatch: built={self._built_count}, expected={self.ntotal}")

    # -----------------------------
    # Helpers: search and merge
    # -----------------------------
    def _search_one_block(self, block_id: int, query_matrix: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = self._block_indices[block_id]
        d, i = idx.search(query_matrix, int(k))
        i = i.astype(np.int64, copy=False)
        valid = i >= 0
        if np.any(valid):
            i[valid] += int(self._block_starts[block_id])
        return np.asarray(d, dtype=np.float32), i

    def _search_gallery_blocks(
        self,
        query_matrix: np.ndarray,
        block_ids: List[int],
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = int(query_matrix.shape[0])
        if len(block_ids) == 0:
            return np.full((B, 0), np.inf, dtype=np.float32), np.full((B, 0), -1, dtype=np.int64)

        gpu_mode = self._gpu_enabled and any(
            bid < len(self._block_devices) and self._block_devices[bid] >= 0 for bid in block_ids
        )

        run_parallel = len(block_ids) >= self.min_parallel_blocks and self.max_workers > 1
        if gpu_mode:
            unique_gpu = {
                self._block_devices[bid]
                for bid in block_ids
                if bid < len(self._block_devices) and self._block_devices[bid] >= 0
            }
            if len(unique_gpu) <= 1:
                run_parallel = False

        outputs: List[Tuple[np.ndarray, np.ndarray]] = []
        prev_omp: Optional[int] = None

        if (not gpu_mode) and hasattr(faiss, "omp_get_max_threads") and hasattr(faiss, "omp_set_num_threads"):
            try:
                prev_omp = int(faiss.omp_get_max_threads())
                faiss.omp_set_num_threads(int(self.faiss_omp_threads))
            except Exception:
                prev_omp = None

        def _run_group(group_block_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
            local: List[Tuple[np.ndarray, np.ndarray]] = []
            for gbid in group_block_ids:
                local.append(self._search_one_block(gbid, query_matrix, k))
            d_cat = np.concatenate([x[0] for x in local], axis=1)
            i_cat = np.concatenate([x[1] for x in local], axis=1)
            return d_cat, i_cat

        try:
            if run_parallel:
                if gpu_mode:
                    groups: Dict[int, List[int]] = {}
                    for bid in block_ids:
                        dev = self._block_devices[bid] if bid < len(self._block_devices) else -1
                        groups.setdefault(int(dev), []).append(int(bid))
                    work_items = list(groups.values())
                else:
                    work_items = [[int(bid)] for bid in block_ids]

                workers = min(self.max_workers, len(work_items))

                if self.persistent_executor:
                    ex = self._get_executor(workers)
                    futures = [ex.submit(_run_group, item) for item in work_items]
                    outputs = [f.result() for f in futures]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futures = [ex.submit(_run_group, item) for item in work_items]
                        outputs = [f.result() for f in futures]
            else:
                for bid in block_ids:
                    outputs.append(self._search_one_block(bid, query_matrix, k))
        finally:
            if prev_omp is not None:
                try:
                    faiss.omp_set_num_threads(prev_omp)
                except Exception:
                    pass

        D_cat = np.concatenate([x[0] for x in outputs], axis=1)
        I_cat = np.concatenate([x[1] for x in outputs], axis=1)
        return D_cat, I_cat

    def _select_topk(
        self,
        D_cat: np.ndarray,
        I_cat: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = int(D_cat.shape[0])
        out_D = np.full((B, k), np.inf if self.metric == "l2" else -np.inf, dtype=np.float32)
        out_I = np.full((B, k), -1, dtype=np.int64)

        for b in range(B):
            ids = I_cat[b]
            dists = D_cat[b]
            mask = ids >= 0
            if not np.any(mask):
                continue

            cand_ids = ids[mask]
            cand_scores = dists[mask]
            take_k = min(k, cand_ids.shape[0])
            if take_k <= 0:
                continue

            if self.metric == "l2":
                part = np.argpartition(cand_scores, kth=take_k - 1)[:take_k]
                ord_idx = part[np.argsort(cand_scores[part])]
            else:
                part = np.argpartition(-cand_scores, kth=take_k - 1)[:take_k]
                ord_idx = part[np.argsort(-cand_scores[part])]

            sel_ids = cand_ids[ord_idx]
            sel_scores = cand_scores[ord_idx]

            out_I[b, :take_k] = sel_ids.astype(np.int64, copy=False)
            out_D[b, :take_k] = sel_scores.astype(np.float32, copy=False)

        return out_D, out_I

    @staticmethod
    def _post_filter(
        idx_row: np.ndarray,
        score_row: np.ndarray,
        top_k: int,
        exclude: set[int],
        allow: Optional[set[int]],
        query_timestamp: Optional[int],
        corpus_timestamps: List[int],
        strict_timestamp_filter: bool,
    ) -> List[Tuple[int, float]]:
        out: List[Tuple[int, float]] = []
        for i, s in zip(idx_row.tolist(), score_row.tolist()):
            ii = int(i)
            if ii < 0:
                continue

            if strict_timestamp_filter and query_timestamp is not None:
                if ii >= len(corpus_timestamps):
                    continue
                cts = int(corpus_timestamps[ii])
                if cts >= 0 and cts >= int(query_timestamp):
                    continue

            if allow is not None and ii not in allow:
                continue
            if ii in exclude:
                continue
            out.append((ii, float(s)))
            if len(out) >= top_k:
                break
        return out

    # -----------------------------
    # Helpers: result materialization
    # -----------------------------
    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        ids_i64 = np.asarray(ids, dtype=np.int64)
        out: List[np.ndarray] = []

        for gid in ids_i64.tolist():
            if gid < 0 or gid >= self.ntotal:
                continue
            block_id = int(gid) // self.block_size
            if block_id < 0 or block_id >= len(self._block_indices):
                continue
            local = int(gid) - int(self._block_starts[block_id])

            idx_obj = self._block_indices[block_id]
            try:
                out.append(np.asarray(idx_obj.reconstruct(local), dtype=np.float32))
            except Exception:
                if hasattr(faiss, "index_gpu_to_cpu") and self._block_devices[block_id] >= 0:
                    cpu_idx = faiss.index_gpu_to_cpu(idx_obj)
                    out.append(np.asarray(cpu_idx.reconstruct(local), dtype=np.float32))

        if len(out) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(out, axis=0)

    def _to_result(self, pairs: List[Tuple[int, float]]) -> List[Dict]:
        if not pairs:
            return []

        ids_np = np.asarray([i for i, _ in pairs], dtype=np.int64)
        vecs = self._reconstruct(ids_np) if self.return_raw else None

        kind = "distance" if self.metric == "l2" else "similarity"
        metric_name = "l2" if self.metric == "l2" else "ip"

        out: List[Dict] = []
        for rank, (idx, score) in enumerate(pairs):
            raw = None
            if vecs is not None and rank < vecs.shape[0]:
                raw = vecs[rank]
            out.append(
                {
                    "idx": int(idx),
                    "raw": raw,
                    "kind": kind,
                    "metric": metric_name,
                    "score": float(score),
                    "meta": self.meta_by_id.get(int(idx)),
                    "rank": rank,
                }
            )
        return out


class FaissRetrieval(FaissRetrievalV4):
    """Optional alias for projects expecting class name FaissRetrieval."""
