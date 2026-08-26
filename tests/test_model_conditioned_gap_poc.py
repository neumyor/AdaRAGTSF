from __future__ import annotations

import numpy as np

from tools.run_model_conditioned_gap_poc import (
    _allocate_budget,
    build_cluster_gap_scores,
    controlled_removal_mask,
    rank01,
)


def test_rank01_preserves_invalid_entries_and_scales_valid_values():
    values = np.asarray([4.0, np.nan, 1.0, 2.0], dtype=np.float32)
    ranks = rank01(values)

    np.testing.assert_allclose(ranks, [1.0, 0.0, 0.0, 0.5])


def test_controlled_removal_takes_central_points_and_leaves_boundary_seeds():
    coordinates = np.asarray([[-3.0], [-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    clusters = np.zeros(7, dtype=np.int64)
    centers = np.asarray([[0.0]], dtype=np.float32)
    removed = controlled_removal_mask(coordinates, clusters, centers, np.asarray([0]), 0.60)

    assert np.count_nonzero(removed) == 4
    assert np.all(removed[[2, 3, 4]])
    assert removed[1] != removed[5]
    assert not removed[0] and not removed[-1]


def test_cluster_gap_score_combines_coverage_and_model_dynamics():
    gap_coordinates = np.asarray([[0.0], [0.1], [10.0]], dtype=np.float32)
    validation_coordinates = np.asarray([[0.05], [9.0], [9.5]], dtype=np.float32)
    validation_clusters = np.asarray([0, 1, 1], dtype=np.int64)
    validation_histories = np.ones((3, 4, 1), dtype=np.float32)
    validation_histories[:, -1, 0] = 2.0
    snapshots = np.zeros((3, 3, 2, 1), dtype=np.float32)
    snapshots[:, 0] = 0.1
    snapshots[:, 1] = np.asarray([[[0.0], [0.0]], [[1.0], [1.0]], [[2.0], [2.0]]])
    snapshots[:, 2] = np.asarray([[[0.0], [0.0]], [[2.0], [2.0]], [[4.0], [4.0]]])

    result = build_cluster_gap_scores(
        gap_coordinates,
        validation_coordinates,
        validation_clusters,
        validation_histories,
        snapshots,
        cluster_count=2,
        neighbors=1,
    )

    assert result["score"][1] > result["score"][0]
    assert result["coverage"][1] > result["coverage"][0]
    assert result["dynamics"][1] > result["dynamics"][0]


def test_budget_allocation_is_exact_and_prefers_high_score_cluster():
    allocation = _allocate_budget(
        np.asarray([0.1, 0.9, 0.2], dtype=np.float32),
        np.asarray([0, 1, 2], dtype=np.int64),
        budget=17,
    )

    assert sum(allocation.values()) == 17
    assert allocation[1] > allocation[0]
    assert allocation[1] > allocation[2]
