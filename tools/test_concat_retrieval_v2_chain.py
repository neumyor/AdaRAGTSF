from __future__ import annotations

import os
import shutil
from types import SimpleNamespace

import numpy as np
import torch

from models.ConcatRetrievalRA import Model as ConcatRetrievalRAModel
from retrieval.retrieval_builder_v2 import RetrievalBuilder
from retrieval.process.faiss_retrieval_v2 import FaissRetrievalV2


class DummyDataset:
    def __init__(self, n: int, seq_len: int, pred_len: int, channels: int, offset: int = 0):
        self.n = int(n)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.offset = int(offset)

    def __len__(self):
        return self.n

    def __getitem__(self, i: int):
        base = self.offset + i
        seq_x = np.stack(
            [np.arange(base, base + self.seq_len, dtype=np.float32) + c * 0.01 for c in range(self.channels)],
            axis=1,
        )
        seq_y = np.stack(
            [np.arange(base + 1, base + 1 + self.pred_len, dtype=np.float32) + c * 0.01 for c in range(self.channels)],
            axis=1,
        )
        seq_x_mark = np.arange(base, base + self.seq_len, dtype=np.float32).reshape(-1, 1)
        seq_y_mark = np.arange(base + self.seq_len, base + self.seq_len + self.pred_len, dtype=np.float32).reshape(-1, 1)
        return i, seq_x, seq_y, seq_x_mark, seq_y_mark


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def smoke_test_builder_uses_faiss_v2(cache_dir: str) -> None:
    cfg = {
        "seq_len": 8,
        "pred_len": 4,
        "channels": 2,
        "signature": "smoke_builder_v2",
        "topk": 2,
        "kb_stride": 1,
        "retriever_impl": "faiss_v2",
        "retrieval_target": "values",
        "cache_dir": cache_dir,
        "embedding_model": {"type": "full_sequence"},
    }

    train = DummyDataset(12, 8, 4, 2, offset=0)
    valid = DummyDataset(6, 8, 4, 2, offset=100)
    test = DummyDataset(6, 8, 4, 2, offset=200)

    rb = RetrievalBuilder(cfg, model=None)
    rb.build_if_needed(train, valid, test)

    _assert(rb.retrievers is not None and len(rb.retrievers) == 2, "retrievers should be initialized")
    _assert(all(isinstance(r, FaissRetrievalV2) for r in rb.retrievers), "retriever_impl=faiss_v2 should instantiate FaissRetrievalV2")


def smoke_test_concat_chain(cache_dir: str) -> None:
    cfg = SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=8,
        pred_len=4,
        enc_in=2,
        hidden_dim=16,
        kb_stride=1,
        max_encode_batch=64,
        concat_norm_mode="none",
        concat_scheme="in_context",
        backbone_model_class="ConcatRATestBackbone",
        backbone_init_params={},
        embedding_model={"type": "tail_focus", "keep_steps": 4},
        normalize_embeddings=False,
        normalize_eps=1e-6,
        difficulty_mode="original",
        retriever_impl="faiss_v2",
        retrieval_cache_dir=cache_dir,
    )

    model = ConcatRetrievalRAModel(cfg)

    train = DummyDataset(16, 8, 4, 2, offset=0)
    valid = DummyDataset(8, 8, 4, 2, offset=100)
    test = DummyDataset(8, 8, 4, 2, offset=200)

    model.prepare_dataset(train, valid, test)

    _assert("valid" in model.retrieval_dict, "retrieval_dict should contain valid split")
    nn_idx = model.retrieval_dict["valid"]["nn_time_idx"]
    _assert(nn_idx.shape == (2, 8, 1), f"unexpected nn_time_idx shape: {nn_idx.shape}")

    x = torch.randn(3, 8, 2)
    idx = torch.tensor([0, 1, 2], dtype=torch.long)
    y_hat, nbr_hist, nbr_fut = model.forecast(x, idx, mode="valid", return_neighbors=True)

    _assert(y_hat.shape == (3, 4, 2), f"unexpected y_hat shape: {y_hat.shape}")
    _assert(nbr_hist.shape == (3, 8, 2), f"unexpected nbr_hist shape: {nbr_hist.shape}")
    _assert(nbr_fut.shape == (3, 4, 2), f"unexpected nbr_fut shape: {nbr_fut.shape}")


if __name__ == "__main__":
    cache_root = "/tmp/concat_ra_v2_chain_smoke"
    if os.path.exists(cache_root):
        shutil.rmtree(cache_root)
    os.makedirs(cache_root, exist_ok=True)

    smoke_test_builder_uses_faiss_v2(cache_dir=os.path.join(cache_root, "builder"))
    print("PASS: RetrievalBuilderV2 uses FaissRetrievalV2")

    smoke_test_concat_chain(cache_dir=os.path.join(cache_root, "concat"))
    print("PASS: ConcatRetrievalRA -> RetrievalBuilderV2 -> FaissRetrievalV2 chain")

    print("ALL CHAIN SMOKE TESTS PASSED")
