from __future__ import annotations

import shutil
import tempfile

import numpy as np

from retrieval.causal_retrieval_builder import CausalRetrievalBuilder, available_vector_backends
from retrieval.process.lancedb_retrieval import LanceDBRetrieval


class TinyDataset:
    def __init__(self, n: int, seq_len: int, pred_len: int, channels: int, offset: int = 0) -> None:
        self.n = int(n)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.offset = int(offset)
        total = self.offset + self.n + self.seq_len + self.pred_len + 8
        base = np.arange(total, dtype=np.float32)[:, None]
        self.series = np.concatenate([base + float(c) * 0.01 for c in range(channels)], axis=1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        start = self.offset + int(i)
        seq_x = self.series[start : start + self.seq_len]
        seq_y = self.series[start + self.seq_len - self.pred_len : start + self.seq_len + self.pred_len]
        seq_x_mark = np.arange(start, start + self.seq_len, dtype=np.float32).reshape(-1, 1)
        seq_y_mark = np.arange(
            start + self.seq_len - self.pred_len,
            start + self.seq_len + self.pred_len,
            dtype=np.float32,
        ).reshape(-1, 1)
        return i, seq_x, seq_y, seq_x_mark, seq_y_mark


def test_lancedb_retrieval_enforces_query_timestamp_filter() -> None:
    root = tempfile.mkdtemp(prefix="raflib_lancedb_test_")
    try:
        retriever = LanceDBRetrieval(
            {
                "uri": root,
                "table_name": "direct_backend",
                "strict_timestamp_filter": True,
            }
        )
        retriever.begin_index(dim=2, metric="l2", params={})
        retriever.add(
            np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32),
            [{"timestamp": i} for i in range(4)],
        )

        rows = retriever.retrieve(
            np.asarray([3.0, 0.0], dtype=np.float32),
            top_k=4,
            filters={"query_timestamp": 2},
        )

        assert [row["idx"] for row in rows] == [1, 0]
        assert all(row["meta"]["timestamp"] < 2 for row in rows)
    finally:
        shutil.rmtree(root)


def test_lancedb_batch_retrieval_matches_single_query_semantics() -> None:
    root = tempfile.mkdtemp(prefix="raflib_lancedb_batch_test_")
    try:
        retriever = LanceDBRetrieval(
            {
                "uri": root,
                "table_name": "batch_backend",
                "strict_timestamp_filter": True,
                "batch_search": "exact",
            }
        )
        retriever.begin_index(dim=2, metric="l2", params={})
        retriever.add(
            np.asarray(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [2.0, 0.0],
                    [3.0, 0.0],
                    [4.0, 0.0],
                ],
                dtype=np.float32,
            ),
            [{"timestamp": i} for i in range(5)],
        )

        queries = np.asarray([[3.0, 0.0], [4.0, 0.0]], dtype=np.float32)
        filters = [{"query_timestamp": 2}, {"query_timestamp": 4, "exclude_indices": [3]}]

        assert retriever.table is None
        batch_rows = retriever.retrieve_batch(queries, top_k=3, filters_list=filters)
        assert retriever.table is not None
        single_rows = [
            retriever.retrieve(queries[i], top_k=3, filters=filters[i])
            for i in range(queries.shape[0])
        ]

        assert [[row["idx"] for row in rows] for rows in batch_rows] == [
            [row["idx"] for row in rows] for rows in single_rows
        ]
        assert all(
            row["meta"]["timestamp"] < filters[i]["query_timestamp"]
            for i, rows in enumerate(batch_rows)
            for row in rows
        )
    finally:
        shutil.rmtree(root)


def test_causal_builder_uses_real_lancedb_backend_and_reloads_cache() -> None:
    assert "lancedb" in available_vector_backends()

    root = tempfile.mkdtemp(prefix="raflib_lancedb_builder_")
    try:
        cfg = {
            "seq_len": 8,
            "pred_len": 4,
            "channels": 2,
            "signature": "lancedb_builder_real",
            "topk": 1,
            "kb_stride": 1,
            "retrieval_backend": "lancedb",
            "retrieval_backend_params": {
                "uri": root,
                "strict_timestamp_filter": True,
            },
            "cache_payload": "minimal",
            "embedding_model": {"type": "tail_focus", "keep_steps": 4},
            "cache_dir": root,
        }
        datasets = (
            TinyDataset(12, 8, 4, 2, offset=0),
            TinyDataset(5, 8, 4, 2, offset=100),
            TinyDataset(5, 8, 4, 2, offset=200),
        )

        builder = CausalRetrievalBuilder(cfg, model=None)
        builder.build_if_needed(*datasets)

        train_idx = builder.retrieval_dict["train"]["nn_time_idx"]
        assert train_idx.shape == (2, 12, 1)
        assert np.all(train_idx[:, 0, :] == -1)
        for query_idx in range(1, train_idx.shape[1]):
            valid = train_idx[:, query_idx, :]
            assert np.all(valid[valid >= 0] < query_idx)

        reloaded = CausalRetrievalBuilder(cfg, model=None)
        reloaded.build_if_needed(*datasets)
        assert np.array_equal(
            builder.retrieval_dict["test"]["nn_time_idx"],
            reloaded.retrieval_dict["test"]["nn_time_idx"],
        )
    finally:
        shutil.rmtree(root)
