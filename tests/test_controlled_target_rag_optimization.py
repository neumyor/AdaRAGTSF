from __future__ import annotations

import numpy as np

from tools.run_controlled_target_rag_optimization import forecast_consistency_rerank


def test_forecast_consistency_rerank_prefers_prediction_shape_after_alignment():
    query_x = np.asarray([[[10.0], [12.0]]], dtype=np.float32)
    query_prediction = np.asarray([[[14.0], [16.0]]], dtype=np.float32)
    train_x = np.asarray(
        [
            [[0.0], [2.0]],
            [[0.0], [2.0]],
            [[0.0], [2.0]],
        ],
        dtype=np.float32,
    )
    train_prediction = np.asarray(
        [
            [[4.0], [6.0]],
            [[10.0], [10.0]],
            [[3.0], [5.0]],
        ],
        dtype=np.float32,
    )
    rows, distances = forecast_consistency_rerank(
        query_x,
        query_prediction,
        train_x,
        train_prediction,
        np.asarray([[1, 2, 0]], dtype=np.int64),
        topk=2,
    )

    assert rows[0, 0] == 0
    assert rows[0, 1] == 2
    assert distances[0, 0] < distances[0, 1]
