from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from contracts.vectorizer import IVectorizer
from contracts.retrieval import IRetrievalProcess


class RetrievalPipeline:
    """
    Minimal pipeline to wire Data -> Vectorizer -> Retrieval -> Head.

    This skeleton focuses on the retrieval part to keep edits small and non-invasive.
    """

    def __init__(self, vectorizer: IVectorizer, retriever: IRetrievalProcess):
        self.vectorizer = vectorizer
        self.retriever = retriever

    def build(self, windows: List[np.ndarray], meta: Optional[List[Dict]] = None) -> None:
        vecs = self.vectorizer.encode(windows)
        self.retriever.build_index(vecs, meta=meta)

    def query(self, window: np.ndarray, top_k: int = 20, filters: Optional[Dict] = None) -> List[Dict]:
        q = self.vectorizer.encode_one(window)
        return self.retriever.retrieve(q, top_k=top_k, filters=filters)


