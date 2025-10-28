import os
import sys
import math
import numpy as np
import torch
import pytest

# Ensure project root on path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from retrieval.process import MemoryRetrieval, MaskedRetrieval
from retrieval.masking import SlidingWindowMaskPolicy


def _make_dummy_index(N: int = 50, D: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D)).astype(np.float32)
    return X


def _basic_retrieval_checks(retriever, vecs: np.ndarray):
    retriever.build_index(vecs, meta=[{"id": i} for i in range(vecs.shape[0])])
    q = vecs[0]
    out = retriever.retrieve(q, top_k=5)
    assert isinstance(out, list) and len(out) > 0
    for d in out:
        assert "idx" in d and isinstance(d["idx"], int)
        assert "score" in d and isinstance(d["score"], float)
        assert "rank" in d and isinstance(d["rank"], int)
        # Unified output schema: raw value and its semantics
        assert "raw" in d and isinstance(d["raw"], float)
        assert "kind" in d and d["kind"] in ("distance", "similarity")


def test_memory_l2_numpy():
    vecs = _make_dummy_index()
    r = MemoryRetrieval(metric='l2', engine='numpy')
    _basic_retrieval_checks(r, vecs)


def test_memory_cosine_numpy():
    vecs = _make_dummy_index()
    r = MemoryRetrieval(metric='cosine', engine='numpy')
    _basic_retrieval_checks(r, vecs)


def test_memory_torch_engine_cpu():
    vecs = _make_dummy_index()
    r = MemoryRetrieval(metric='cosine', engine='torch')
    _basic_retrieval_checks(r, vecs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_memory_torch_engine_cuda():
    vecs = _make_dummy_index()
    r = MemoryRetrieval(metric='cosine', engine='torch')
    r.build_index(vecs)
    # Move internal index tensor to CUDA to exercise GPU path
    r.index = r.index.cuda()
    q = vecs[1]
    out = r.retrieve(q, top_k=5)
    assert isinstance(out, list) and len(out) > 0
    for d in out:
        assert "raw" in d and "kind" in d


def test_masked_retrieval_sliding_window():
    N, D = 40, 8
    vecs = _make_dummy_index(N=N, D=D)
    base = MemoryRetrieval(metric='cosine', engine='numpy')
    wrapped = MaskedRetrieval(base=base, policy=SlidingWindowMaskPolicy())
    wrapped.build_index(vecs, meta=None)

    # Build context: forbid neighbors around current_index
    current_index = 10
    ctx = {
        'context': {
            'current_index': current_index,
            'n_train': N,
            'seq_len': 8,
            'pred_len': 8,
        }
    }
    q = vecs[current_index]
    raw = base.retrieve(q, top_k=10, filters=None)
    masked = wrapped.retrieve(q, top_k=10, filters=ctx)

    # Ensure masked results exclude the forbidden window neighborhood
    forbidden = set(range(max(0, current_index - (8 + 8 - 1)), min(N - 1, current_index + (8 + 8 - 1)) + 1))
    assert all(d['idx'] not in forbidden for d in masked), "Masked retriever returned forbidden indices"
    # And still returns up to requested K (or fewer if impossible)
    assert len(masked) <= 10 and len(masked) >= 1
