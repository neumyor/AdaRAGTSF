from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from contracts.retrieval import IRetrievalProcess


class TorchMemoryRetrieval(IRetrievalProcess):
    """
    In-memory cosine retrieval with optional temperature softmax weighting.
    Designed to mirror RAFT RetrievalTool's scoring behavior, but through a clean interface.
    """

    def __init__(self, temperature: float = 0.1) -> None:
        self.temperature = temperature
        self.device = torch.device("cpu")
        self.index: Optional[torch.Tensor] = None  # (N, D)
        self.meta: Optional[List[Dict]] = None

    def build_index(self, vectors: np.ndarray, meta: Optional[List[Dict]] = None) -> None:
        assert vectors.ndim == 2
        self.index = torch.tensor(vectors, dtype=torch.float32)
        self.meta = meta if meta is not None else [None] * vectors.shape[0]

    def _similarities(self, query_vec: np.ndarray) -> torch.Tensor:
        assert self.index is not None
        q = torch.tensor(query_vec, dtype=torch.float32)
        q = q / (torch.norm(q) + 1e-8)
        X = self.index / (torch.norm(self.index, dim=1, keepdim=True) + 1e-8)
        return torch.mv(X, q)

    def retrieve(self, query_vec: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        assert self.index is not None
        sims = self._similarities(query_vec)
        # No server-side filters implemented for now
        values, idx = torch.topk(sims, k=min(top_k, sims.shape[0]))
        # Temperature softmax weights (optional to expose)
        prob = F.softmax(values / self.temperature, dim=0).cpu().numpy()
        result: List[Dict] = []
        for rank, (i, score, p) in enumerate(zip(idx.cpu().numpy().tolist(), values.cpu().numpy().tolist(), prob.tolist())):
            result.append({"idx": i, "score": float(score), "weight": float(p), "meta": None if self.meta is None else self.meta[i], "rank": rank})
        return result

    def rerank(self, query, cands: List[Dict]) -> List[Dict]:
        # Identity by default; can plug learning-to-rank here
        return cands

    def fuse(self, lists: List[List[Dict]]) -> List[Dict]:
        # Reciprocal Rank Fusion
        accum: Dict[int, float] = {}
        for cand_list in lists:
            for d in cand_list:
                ridx = d.get("idx")
                rank = d.get("rank", 0)
                accum[ridx] = accum.get(ridx, 0.0) + 1.0 / (60.0 + rank)
        merged = [{"idx": i, "score": s} for i, s in accum.items()]
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged


