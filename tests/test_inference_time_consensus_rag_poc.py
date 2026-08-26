import numpy as np

from tools.run_inference_time_consensus_rag_poc import (
    aligned_retrieval_forecast,
    blended_prediction,
    consensus_donor_rows,
    select_alphas,
)


def test_aligned_retrieval_forecast_uses_query_level_and_donor_change():
    query = np.asarray([[[10.0], [12.0], [14.0]]], dtype=np.float32)
    train_x = np.asarray(
        [[[0.0], [1.0], [2.0]], [[5.0], [6.0], [7.0]]], dtype=np.float32
    )
    train_y = np.asarray(
        [[[3.0], [4.0]], [[9.0], [11.0]]], dtype=np.float32
    )

    prediction = aligned_retrieval_forecast(
        query,
        train_x,
        train_y,
        np.asarray([[0]], dtype=np.int64),
        np.asarray([0.1], dtype=np.float32),
        1.0,
        1.0,
        8,
    )

    np.testing.assert_allclose(prediction[0, :, 0], [15.0, 16.0])


def test_consensus_donor_rows_selects_closest_transition():
    candidates = np.asarray([[0, 1, 2], [2, 1, 0]], dtype=np.int64)
    transitions = np.asarray([[0.0, 0.0], [2.0, 2.0], [5.0, 5.0]], dtype=np.float32)
    prototype = np.asarray([[1.9, 2.1], [4.8, 5.1]], dtype=np.float32)

    rows = consensus_donor_rows(candidates, transitions, prototype, 1)

    np.testing.assert_array_equal(rows[:, 0], [1, 2])


def test_blending_changes_only_targeted_queries():
    base = np.zeros((3, 2, 1), dtype=np.float32)
    retrieved = np.ones_like(base)
    result = blended_prediction(base, retrieved, np.asarray([True, False, True]), 0.2)

    np.testing.assert_allclose(result[[0, 2]], 0.2)
    np.testing.assert_allclose(result[1], 0.0)


def test_alpha_selection_uses_development_target_only():
    base = np.zeros((3, 1, 1), dtype=np.float32)
    target = np.asarray([[[1.0]], [[0.0]], [[100.0]]], dtype=np.float32)
    retrieved = {
        name: np.asarray([[[1.0]], [[0.0]], [[-100.0]]], dtype=np.float32)
        for name in ("Latent-RAG", "Time-RAG", "Query-Consensus-RAG")
    }
    development = np.asarray([True, True, False])
    development_target = np.asarray([True, False, False])

    selected, _ = select_alphas(
        base, retrieved, target, development, development_target, [0.0, 0.5, 1.0]
    )

    assert selected == {
        "Latent-RAG": 1.0,
        "Time-RAG": 1.0,
        "Query-Consensus-RAG": 1.0,
    }
