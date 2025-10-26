from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from contracts.retrieval import IBuildableRetrieval

try:
    import faiss  # type: ignore
    _has_faiss = True
except Exception:
    faiss = None  # type: ignore
    _has_faiss = False


class FaissRetrieval(IBuildableRetrieval):
    """
    FAISS-based retrieval supporting incremental build and persistence.

    Notes:
    - metric: "l2" or "ip". For cosine, normalize vectors and use "ip".
    - index types via params["index"]: "flat", "ivf_flat", "ivf_pq".
    - Additional params: nlist, nprobe, pq_m, pq_bits, ondisk (bool).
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
        # For IVF/PQ we should train before add; basic path: sample up to 256k
        if self._needs_train():
            train_sz = min(256_000, vectors.shape[0])
            sel = np.random.choice(vectors.shape[0], size=train_sz, replace=(train_sz > vectors.shape[0]))
            self.train(vectors[sel])
        self.add(vectors, meta)
        self.finalize()

    # --- Incremental build API ---
    def begin_index(self, dim: int, metric: str = "l2", params: Optional[Dict] = None) -> None:
        self.dim = int(dim)
        self.metric = metric or "l2"
        self.params = params.copy() if params else {}
        index_type = self.params.get("index", "flat")
        if index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dim) if self.metric == "l2" else faiss.IndexFlatIP(self.dim)
        elif index_type in ("ivf_flat", "ivf_pq"):
            nlist = int(self.params.get("nlist", 4096))
            quantizer = faiss.IndexFlatL2(self.dim) if self.metric == "l2" else faiss.IndexFlatIP(self.dim)
            if index_type == "ivf_flat":
                self.index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_L2 if self.metric == "l2" else faiss.METRIC_INNER_PRODUCT)
            else:
                pq_m = int(self.params.get("pq_m", 64))
                pq_bits = int(self.params.get("pq_bits", 8))
                self.index = faiss.IndexIVFPQ(quantizer, self.dim, nlist, pq_m, pq_bits)
            nprobe = int(self.params.get("nprobe", 16))
            self.index.nprobe = nprobe
            # Optional: On-Disk inverted lists to reduce RAM
            try:
                if self.params.get("ondisk", False):
                    ondisk_path = str(self.params.get("ondisk_path", "faiss_invlists.dat"))
                    # code_size depends on index type; FAISS exposes .code_size on IVF indexes
                    code_size = int(getattr(self.index, 'code_size', self.dim * 4))
                    il = faiss.OnDiskInvertedLists(nlist, code_size, ondisk_path)
                    self.index.replace_invlists(il)
                    # Prevent FAISS from attempting to free OnDiskInvertedLists
                    self.index.own_invlists = False
            except Exception:
                # Fallback silently to in-memory lists
                pass
        else:
            raise ValueError(f"Unknown FAISS index type: {index_type}")

    def _needs_train(self) -> bool:
        from faiss import IndexIVFFlat, IndexIVFPQ
        return isinstance(self.index, (IndexIVFFlat, IndexIVFPQ))

    def train(self, train_vectors: np.ndarray) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")
        if self._needs_train():
            if not self.index.is_trained:  # type: ignore[attr-defined]
                self.index.train(train_vectors)

    def add(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.index is None:
            raise RuntimeError("Index not initialized; call begin_index first")
        self.index.add(vectors)
        if meta is not None:
            if self.meta is None:
                self.meta = []
            self.meta.extend(meta)

    def finalize(self) -> None:
        # No-op for current FAISS types; kept for interface parity
        pass

    def save(self, path: str) -> None:
        if self.index is None:
            raise RuntimeError("Index not built")
        faiss.write_index(self.index, path)

    def load(self, path: str) -> None:
        self.index = faiss.read_index(path)

    # --- Query ---
    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        k = min(top_k, self.index.ntotal)
        q = query_vec.reshape(1, -1).astype(np.float32)
        # For cosine be sure vectors/queries were normalized by caller (policy decision)
        scores, idx = self.index.search(q, k)
        scores = scores[0]
        idx = idx[0]
        # Client-side filters (exclude/allow) if provided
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
        for rank, (i, sc) in enumerate(pairs[:k]):
            result.append({
                "idx": int(i),
                # raw: FAISS native output — L2 distance or inner-product similarity
                "raw": float(sc),
                "kind": kind,
                "metric": metric_name,
                # score kept for backward-compatibility (=raw)
                "score": float(sc),
                "meta": None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None,
                "rank": rank,
            })
        return result

    def rerank(self, query, cands: List[Dict]) -> List[Dict]:
        return cands

    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        merged = [d for lst in lists for d in lst]
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return merged


