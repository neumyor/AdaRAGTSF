from __future__ import annotations

import numpy as np

from tools.run_target_centered_rag_optimization import (
    candidate_pseudo_labels,
    choose_target_queries,
    temporal_masks,
    weighted_retrieval_targets,
)


def test_temporal_masks_keep_an_explicit_embargo():
    masks = temporal_masks(1000, development_fraction=0.5, embargo=120)

    assert np.flatnonzero(masks["development"])[-1] == 439
    assert np.flatnonzero(masks["confirmation"])[0] == 560
    assert np.count_nonzero(~masks["development"] & ~masks["confirmation"]) == 120
    assert not np.any(masks["development"] & masks["confirmation"])


def test_weighted_targets_align_neighbor_future_and_residual_to_query_scale():
    query_x = np.asarray([[[10.0], [12.0]]], dtype=np.float32)
    query_prediction = np.asarray([[[13.0], [14.0]]], dtype=np.float32)
    train_x = np.asarray([[[0.0], [2.0]], [[1.0], [3.0]]], dtype=np.float32)
    train_y = np.asarray([[[4.0], [6.0]], [[5.0], [7.0]]], dtype=np.float32)
    train_residual = np.asarray([[[1.0], [2.0]], [[1.0], [2.0]]], dtype=np.float32)
    result = weighted_retrieval_targets(
        query_x,
        query_prediction,
        train_x,
        train_y,
        train_residual,
        np.asarray([[0, 1]], dtype=np.int64),
        np.asarray([[1.0, 1.0]], dtype=np.float32),
    )

    np.testing.assert_allclose(result["retrieval_future"][0, :, 0], [14.0, 16.0])
    np.testing.assert_allclose(result["residual_correction"][0, :, 0], [1.0, 2.0])
    assert result["neighbor_count"].tolist() == [2]


def test_candidate_labels_cover_residual_and_future_blends():
    prediction = np.asarray([[[2.0]]], dtype=np.float32)
    retrieval = np.asarray([[[6.0]]], dtype=np.float32)
    residual = np.asarray([[[1.0]]], dtype=np.float32)
    labels = candidate_pseudo_labels(prediction, retrieval, residual, [0.5])

    np.testing.assert_allclose(labels["residual_beta_0.50"], [[[2.5]]])
    np.testing.assert_allclose(labels["future_beta_0.50"], [[[4.0]]])


def test_query_selection_is_label_free_and_respects_budget_and_quality():
    config = {
        "selection": {"budget": 2},
        "retrieval": {
            "min_neighbors": 4,
            "consensus_quantile": 1.0,
            "correction_norm_quantile": 1.0,
        },
    }
    selected, summary = choose_target_queries(
        score=np.asarray([0.1, 0.8, 0.9, 0.7], dtype=np.float32),
        base_eligible=np.asarray([True, True, True, True]),
        residual_spread=np.asarray([0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        correction_norm=np.asarray([0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        neighbor_count=np.asarray([8, 8, 3, 8]),
        config=config,
    )

    assert selected.tolist() == [1, 3]
    assert summary["selected"] == 2
