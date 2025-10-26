from __future__ import annotations

"""
MemoryRetrieval
----------------
Unified in-memory retrieval backend that subsumes prior MSE/Cosine/Torch variants
into a single, parameterized implementation.

Design goals:
- One codepath for build/retrieve with configurable metric and engine
- Minimal surface: one-shot build_index (no incremental/persistency)
- Compatible with MaskedRetrieval for client-side masking/filters

Parameters:
- metric: 'l2' (equiv. to negative MSE ranking) or 'cosine'
- engine: 'numpy' (default) or 'torch'
- normalize: for cosine metric, vectors/queries are L2-normalized

Notes on device:
- engine='numpy': index kept as np.ndarray on CPU
- engine='torch': index kept as torch.Tensor on CPU; callers may move it to CUDA
  (e.g., retriever.index = retriever.index.cuda()) for GPU similarity/topk
"""

from typing import Dict, List, Optional

import numpy as np
from contracts.retrieval import IRetrievalProcess

try:
    import torch
except Exception:
    torch = None  # type: ignore


class MemoryRetrieval(IRetrievalProcess):
    def __init__(self, metric: str = 'l2', engine: str = 'numpy', normalize: Optional[bool] = None) -> None:
        self.metric = metric  # 'l2' or 'cosine'
        self.engine = engine  # 'numpy' or 'torch'
        # For cosine, default to True; for l2 default to False
        self.normalize = (normalize if normalize is not None else (metric == 'cosine'))
        self.index = None
        self.meta: Optional[List[Dict]] = None

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        assert vectors.ndim == 2
        if self.engine == 'numpy':
            X = vectors.astype(np.float32)
            if self.metric == 'cosine' and self.normalize:
                norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
                X = X / norms
            self.index = X
        elif self.engine == 'torch':
            if torch is None:
                raise ImportError('torch is required for engine="torch"')
            X = torch.tensor(vectors, dtype=torch.float32)
            if self.metric == 'cosine' and self.normalize:
                X = X / (torch.norm(X, dim=1, keepdim=True) + 1e-12)
            self.index = X
        else:
            raise ValueError(f'Unknown engine: {self.engine}')
        self.meta = meta if meta is not None else [None] * vectors.shape[0]

    def _scores_numpy(self, q: np.ndarray) -> np.ndarray:
        assert isinstance(self.index, np.ndarray)
        if self.metric == 'l2':
            diffs = self.index - q.reshape(1, -1).astype(np.float32)
            mse = (diffs ** 2).mean(axis=1)
            return -mse
        elif self.metric == 'cosine':
            qq = q.astype(np.float32)
            if self.normalize:
                qq = qq / (np.linalg.norm(qq) + 1e-12)
            return (self.index @ qq)
        else:
            raise ValueError(f'Unknown metric: {self.metric}')

    def _scores_torch(self, q: np.ndarray):
        assert torch is not None and self.index is not None and isinstance(self.index, torch.Tensor)
        dev = self.index.device
        q_t = torch.tensor(q, dtype=torch.float32, device=dev)
        if self.metric == 'l2':
            diffs = self.index - q_t.unsqueeze(0)
            mse = (diffs.pow(2).mean(dim=1))
            return -mse
        elif self.metric == 'cosine':
            if self.normalize:
                q_t = q_t / (torch.norm(q_t) + 1e-12)
            X = self.index if not self.normalize else self.index  # already normalized at build
            return torch.mv(X, q_t)
        else:
            raise ValueError(f'Unknown metric: {self.metric}')

    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        k = int(min(top_k, (self.index.shape[0] if isinstance(self.index, np.ndarray) else self.index.shape[0])))
        # Basic allow/exclude support (MaskedRetrieval 更推荐)
        allow = set(filters.get('allow_indices', [])) if filters and filters.get('allow_indices') else None
        exclude = set(filters.get('exclude_indices', [])) if filters and filters.get('exclude_indices') else set()

        if self.engine == 'numpy':
            scores = self._scores_numpy(query_vec)
            # 排除在 here：将其分数置为 -inf
            if allow is not None:
                # 修复：allowlist 应该从全 False 开始，仅保留 allow 中的索引
                mask = np.zeros_like(scores, dtype=bool)
                if len(allow) > 0:
                    allow_idx = np.array(list(allow), dtype=np.int64)
                    allow_idx = allow_idx[(allow_idx >= 0) & (allow_idx < scores.shape[0])]
                    if allow_idx.size > 0:
                        mask[allow_idx] = True
                scores = np.where(mask, scores, -np.inf)
            if len(exclude) > 0:
                ex_idx = np.array(list(exclude), dtype=np.int64)
                ex_idx = ex_idx[(ex_idx >= 0) & (ex_idx < scores.shape[0])]
                scores[ex_idx] = -np.inf
            if k <= 0:
                return []
            # topk on numpy
            idx = np.argpartition(scores, kth=max(scores.shape[0]-k, 0))[-k:]
            idx = idx[np.argsort(scores[idx])[::-1]]
            result_idx = idx.tolist()
            result_scores = scores[idx].tolist()
        else:
            scores_t = self._scores_torch(query_vec)
            if allow is not None:
                mask = torch.full((scores_t.shape[0],), float('-inf'), device=scores_t.device)
                allow_idx = torch.tensor(list(allow), dtype=torch.long, device=scores_t.device)
                mask[allow_idx] = 0.0
                scores_t = scores_t + mask
            if len(exclude) > 0:
                ex = torch.tensor([i for i in exclude if 0 <= i < scores_t.shape[0]], dtype=torch.long, device=scores_t.device)
                scores_t[ex] = float('-inf')
            if k <= 0:
                return []
            vals, inds = torch.topk(scores_t, k=k)
            result_idx = inds.detach().cpu().numpy().tolist()
            result_scores = vals.detach().cpu().numpy().tolist()

        result: List[Dict] = []
        # Normalize output schema: include raw value and its semantics (kind/metric)
        kind = 'distance' if self.metric == 'l2' else 'similarity'
        metric_name = 'l2' if self.metric == 'l2' else 'cosine'
        for rank, (i, sc) in enumerate(zip(result_idx, result_scores)):
            meta = None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None
            result.append({
                'idx': int(i),
                # raw: original metric output; for l2 it's a distance (smaller better), for cosine it's similarity (larger better)
                'raw': float(sc),
                'kind': kind,
                'metric': metric_name,
                # score kept for backward-compatibility (=raw). Downstream models should prefer 'raw' + 'kind'
                'score': float(sc),
                'meta': meta,
                'rank': rank,
            })
        return result

    def rerank(self, query, cands: List[Dict]) -> List[Dict]:
        return cands

    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        merged = [d for lst in lists for d in lst]
        merged.sort(key=lambda x: x.get('score', 0.0), reverse=True)
        return merged


