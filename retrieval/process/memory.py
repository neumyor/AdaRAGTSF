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
        self.normalize = (normalize if normalize is not None else (metric == 'cosine'))
        self.index = None
        self.meta: Optional[List[Dict]] = None

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        if self.engine == 'numpy':
            X = vectors.astype(np.float32)
            if self.metric == 'cosine' and self.normalize:
                norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
                X = X / norms
            self.index = X
        elif self.engine == 'torch':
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
        k = min(top_k, self.index.shape[0])
        allow = set(filters.get('allow_indices', [])) if filters and filters.get('allow_indices') else None
        exclude = set(filters.get('exclude_indices', [])) if filters and filters.get('exclude_indices') else set()

        if self.engine == 'numpy':
            scores = self._scores_numpy(query_vec)
            if allow is not None:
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

            idx = np.argpartition(scores, kth=max(scores.shape[0]-k, 0))[-k:]
            idx = idx[np.argsort(scores[idx])[::-1]]
            result_idx = idx.tolist()
            result_scores = scores[idx].tolist()
            cand_vecs = self.index[idx]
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
            vals, inds = torch.topk(scores_t, k=k)
            result_idx = inds.detach().cpu().numpy().tolist()
            result_scores = vals.detach().cpu().numpy().tolist()
            cand_vecs_t = self.index.index_select(0, inds)
            cand_vecs = cand_vecs_t.detach().cpu().numpy()

        result: List[Dict] = []
        kind = 'distance' if self.metric == 'l2' else 'similarity'
        metric_name = 'l2' if self.metric == 'l2' else 'cosine'
        for rank, (pos, i, sc) in enumerate(zip(range(len(result_idx)), result_idx, result_scores)):
            meta = None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None
            result.append({
                'idx': int(i),
                'raw': cand_vecs[pos],
                'kind': kind,
                'metric': metric_name,
                'score': float(sc),
                'meta': meta,
                'rank': rank,
            })
        return result

    # Batch retrieval accelerated via matrix computations (NumPy and Torch engines)
    def retrieve_batch(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        filters_list: Optional[List[Optional[Dict]]] = None,
    ) -> List[List[Dict]]:
        if query_matrix.ndim != 2:
            raise ValueError('query_matrix must be 2D (B, D)')
        B = int(query_matrix.shape[0])
        N = int(self.index.shape[0])
        k = min(int(top_k), N)
        if k <= 0 or N == 0:
            return [[] for _ in range(B)]

        # Normalize filters list
        if filters_list is None:
            per_query: List[Optional[Dict]] = [None] * B
        elif len(filters_list) == B:
            per_query = list(filters_list)
        elif len(filters_list) == 1:
            per_query = [filters_list[0]] * B
        else:
            raise ValueError('filters_list must be None, length 1, or match batch size')

        if self.engine == 'numpy':
            assert isinstance(self.index, np.ndarray)
            X = self.index  # (N, D)
            Q = query_matrix.astype(np.float32)  # (B, D)
            if self.metric == 'cosine' and self.normalize:
                q_norm = np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
                Q = Q / q_norm

            if self.metric == 'cosine':
                S = Q @ X.T  # (B, N)
            elif self.metric == 'l2':
                dots = Q @ X.T  # (B, N)
                x_ss = (X * X).sum(axis=1)  # (N,)
                q_ss = (Q * Q).sum(axis=1)  # (B,)
                dist2 = q_ss[:, None] + x_ss[None, :] - 2.0 * dots
                S = -dist2 / float(X.shape[1])
            else:
                raise ValueError(f'Unknown metric: {self.metric}')

            # Apply per-query filters (allow/exclude)
            for b in range(B):
                fb = per_query[b]
                if not fb:
                    continue
                if fb.get('allow_indices') is not None:
                    allow = np.asarray(list(set(int(i) for i in fb.get('allow_indices', []) if 0 <= int(i) < N)), dtype=np.int64)
                    if allow.size == 0:
                        S[b, :] = -np.inf
                    else:
                        row_mask = np.zeros((N,), dtype=bool)
                        row_mask[allow] = True
                        S[b, :] = np.where(row_mask, S[b, :], -np.inf)
                exclude = fb.get('exclude_indices') or []
                if exclude:
                    ex = np.asarray([int(i) for i in exclude if 0 <= int(i) < N], dtype=np.int64)
                    if ex.size > 0:
                        S[b, ex] = -np.inf

            # Top-k per row
            idx_part = np.argpartition(S, kth=max(N - k, 0), axis=1)[:, -k:]
            part_vals = np.take_along_axis(S, idx_part, axis=1)
            order = np.argsort(part_vals, axis=1)[:, ::-1]
            top_idx = np.take_along_axis(idx_part, order, axis=1)  # (B, k)
            top_vals = np.take_along_axis(part_vals, order, axis=1)

            results: List[List[Dict]] = []
            kind = 'distance' if self.metric == 'l2' else 'similarity'
            metric_name = 'l2' if self.metric == 'l2' else 'cosine'
            for b in range(B):
                cur_idx = top_idx[b].tolist()
                cur_vals = top_vals[b].tolist()
                cand_vecs = X[cur_idx]
                cur: List[Dict] = []
                for rank, (i, sc) in enumerate(zip(cur_idx, cur_vals)):
                    meta = None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None
                    cur.append({
                        'idx': int(i),
                        'raw': cand_vecs[rank],
                        'kind': kind,
                        'metric': metric_name,
                        'score': float(sc),
                        'meta': meta,
                        'rank': rank,
                    })
                results.append(cur)
            return results

        elif self.engine == 'torch':
            assert torch is not None and isinstance(self.index, torch.Tensor)
            X = self.index  # (N, D)
            dev = X.device
            Q = torch.tensor(query_matrix, dtype=torch.float32, device=dev)  # (B, D)
            if self.metric == 'cosine' and self.normalize:
                Q = Q / (torch.norm(Q, dim=1, keepdim=True) + 1e-12)

            if self.metric == 'cosine':
                S = torch.matmul(Q, X.transpose(0, 1))  # (B, N)
            elif self.metric == 'l2':
                dots = torch.matmul(Q, X.transpose(0, 1))
                x_ss = (X * X).sum(dim=1)  # (N,)
                q_ss = (Q * Q).sum(dim=1)  # (B,)
                dist2 = q_ss.unsqueeze(1) + x_ss.unsqueeze(0) - 2.0 * dots
                S = -dist2 / float(X.shape[1])
            else:
                raise ValueError(f'Unknown metric: {self.metric}')

            # Apply per-query filters (allow/exclude)
            neg_inf = torch.tensor(float('-inf'), dtype=S.dtype, device=S.device)
            for b in range(B):
                fb = per_query[b]
                if not fb:
                    continue
                row = S[b]
                if fb.get('allow_indices') is not None:
                    allow_idx = [int(i) for i in fb.get('allow_indices', []) if 0 <= int(i) < N]
                    if len(allow_idx) == 0:
                        row[:] = neg_inf
                    else:
                        mask = torch.zeros((N,), dtype=torch.bool, device=S.device)
                        mask[torch.tensor(allow_idx, dtype=torch.long, device=S.device)] = True
                        row[:] = torch.where(mask, row, neg_inf)
                exclude = fb.get('exclude_indices') or []
                if len(exclude) > 0:
                    ex = torch.tensor([int(i) for i in exclude if 0 <= int(i) < N], dtype=torch.long, device=S.device)
                    if ex.numel() > 0:
                        row.index_fill_(0, ex, neg_inf)

            vals, inds = torch.topk(S, k=k, dim=1)

            results: List[List[Dict]] = []
            kind = 'distance' if self.metric == 'l2' else 'similarity'
            metric_name = 'l2' if self.metric == 'l2' else 'cosine'
            for b in range(B):
                cur_idx_t = inds[b]
                cur_vals_t = vals[b]
                cand_vecs_t = X.index_select(0, cur_idx_t)
                cur_idx = cur_idx_t.detach().cpu().numpy().tolist()
                cur_vals = cur_vals_t.detach().cpu().numpy().tolist()
                cand_vecs = cand_vecs_t.detach().cpu().numpy()
                cur: List[Dict] = []
                for rank, (i, sc) in enumerate(zip(cur_idx, cur_vals)):
                    meta = None if self.meta is None else self.meta[i] if 0 <= i < len(self.meta) else None
                    cur.append({
                        'idx': int(i),
                        'raw': cand_vecs[rank],
                        'kind': kind,
                        'metric': metric_name,
                        'score': float(sc),
                        'meta': meta,
                        'rank': rank,
                    })
                results.append(cur)
            return results

        else:
            raise ValueError(f'Unknown engine: {self.engine}')

    # Private: reconstruct original vectors by ids
    def _reconstruct(self, ids: np.ndarray) -> np.ndarray:
        assert self.index is not None
        if isinstance(self.index, np.ndarray):
            ids = ids.astype(np.int64)
            return self.index[ids]
        else:
            # torch engine path
            import numpy as _np
            import torch as _torch
            assert isinstance(self.index, _torch.Tensor)
            ids_t = _torch.tensor(ids.astype(_np.int64), dtype=_torch.long, device=self.index.device)
            rows = self.index.index_select(0, ids_t).detach().cpu().numpy()
            return rows


