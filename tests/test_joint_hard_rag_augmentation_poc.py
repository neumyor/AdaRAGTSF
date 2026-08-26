import numpy as np

from tools.run_joint_hard_rag_augmentation_poc import (
    filter_neighbors_to_same_cluster,
    model_behavior_features,
    neighbor_label_affinity,
    select_addressable_clusters,
    temporal_masks,
)


def test_model_behavior_features_are_label_free_and_track_rag_correction():
    histories = np.arange(4 * 6 * 2, dtype=np.float32).reshape(4, 6, 2)
    baseline = np.repeat(histories[:, -1:, :], 3, axis=1)
    retrieval = baseline.copy()
    retrieval[2] += 2.0
    features, diagnostics = model_behavior_features(histories, baseline, retrieval)

    assert features.shape == (4, 12)
    assert np.all(np.isfinite(features))
    assert diagnostics["rag_correction_magnitude"][2] > 0.0
    assert np.all(diagnostics["rag_correction_magnitude"][[0, 1, 3]] == 0.0)


def test_model_behavior_features_use_train_scale_floor_for_flat_windows():
    histories = np.zeros((2, 6, 2), dtype=np.float32)
    baseline = np.ones((2, 3, 2), dtype=np.float32)
    retrieval = baseline + 0.5
    _, diagnostics = model_behavior_features(
        histories,
        baseline,
        retrieval,
        scale_floor=np.asarray([0.25, 0.5], dtype=np.float32),
    )

    assert np.allclose(diagnostics["baseline_forecast_magnitude"], 3.0)
    assert np.allclose(diagnostics["rag_correction_magnitude"], 1.5)


def test_temporal_masks_leave_requested_embargo():
    masks = temporal_masks(1000, 0.5, 120)
    assert masks["development"].sum() == 440
    assert masks["confirmation"].sum() == 440
    assert not np.any(masks["development"] & masks["confirmation"])


def test_cluster_selection_requires_joint_hardness_and_positive_rag_gain():
    clusters = np.repeat(np.arange(4), 50)
    development = np.ones(200, dtype=bool)
    baseline_error = np.concatenate(
        [
            np.full(50, 1.6),
            np.full(50, 1.4),
            np.full(50, 0.6),
            np.full(50, 1.5),
        ]
    )
    rag_gain = np.concatenate(
        [
            np.full(50, 0.3),
            np.full(50, 0.1),
            np.full(50, 0.3),
            np.full(50, -0.2),
        ]
    )
    selected, stats, hard = select_addressable_clusters(
        clusters,
        development,
        baseline_error,
        rag_gain,
        cluster_count=4,
        min_cluster_count=20,
        target_fraction=0.2,
        hard_percent=20.0,
    )

    assert selected.tolist() == [0]
    assert stats["0"]["eligible"]
    assert not stats["2"]["eligible"]
    assert not stats["3"]["eligible"]
    assert hard.sum() == 40


def test_cluster_selection_can_require_rag_gain_enrichment():
    clusters = np.repeat(np.arange(4), 50)
    development = np.ones(200, dtype=bool)
    baseline_error = np.concatenate(
        [np.full(50, 1.6), np.full(50, 1.4), np.full(50, 0.6), np.full(50, 1.5)]
    )
    rag_gain = np.concatenate(
        [np.full(50, 0.3), np.full(50, 0.1), np.full(50, 0.3), np.full(50, -0.2)]
    )
    selected, stats, _ = select_addressable_clusters(
        clusters,
        development,
        baseline_error,
        rag_gain,
        cluster_count=4,
        min_cluster_count=20,
        target_fraction=0.7,
        hard_percent=20.0,
        min_rag_gain_enrichment=1.05,
    )

    assert selected.tolist() == [0]
    assert stats["0"]["rag_gain_enrichment"] > 1.05
    assert stats["1"]["rag_gain_enrichment"] < 1.05
    assert not stats["1"]["eligible"]


def test_neighbor_label_affinity_counts_local_target_support():
    reference = np.asarray([[0.0], [0.1], [1.0], [1.1]], dtype=np.float32)
    query = np.asarray([[0.05], [1.05]], dtype=np.float32)
    target = np.asarray([True, True, False, False])

    affinity, nearest_distance = neighbor_label_affinity(reference, query, target, neighbors=2)

    np.testing.assert_allclose(affinity, [1.0, 0.0])
    np.testing.assert_allclose(nearest_distance, [0.05, 0.05], atol=1.0e-6)


def test_same_cluster_neighbor_filter_preserves_order_and_marks_missing():
    neighbors = np.asarray(
        [
            [1, 2, 3],
            [0, 2, 3],
            [0, 1, 3],
            [0, 1, 2],
        ],
        dtype=np.int64,
    )
    clusters = np.asarray([0, 0, 1, 2], dtype=np.int64)

    filtered = filter_neighbors_to_same_cluster(neighbors, clusters)

    assert filtered[0].tolist() == [1, -1, -1]
    assert filtered[1].tolist() == [0, -1, -1]
    assert filtered[2].tolist() == [-1, -1, -1]
    assert filtered[3].tolist() == [-1, -1, -1]
