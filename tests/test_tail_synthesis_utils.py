from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tools.tail_synthesis_utils import (
    align_and_average_neighbor_futures,
    build_tail_detector_features,
    causal_topk_neighbors,
    collect_windows,
    random_causal_neighbors,
    synthesize_aligned_neighbor_mix,
    synthesize_retrieved_transition_graft,
)


def test_collect_windows_preserves_absolute_offsets_and_future_boundary():
    dataset = SimpleNamespace(
        data_x=np.arange(18, dtype=np.float32).reshape(9, 2),
        data_y=np.arange(18, dtype=np.float32).reshape(9, 2),
        seq_len=3,
        pred_len=2,
        window_start_offset=100,
        __len__=lambda self: 5,
    )

    class SizedNamespace(SimpleNamespace):
        def __len__(self):
            return 5

    dataset = SizedNamespace(**dataset.__dict__)
    histories, futures, starts = collect_windows(dataset)

    assert histories.shape == (5, 3, 2)
    assert futures.shape == (5, 2, 2)
    np.testing.assert_array_equal(starts, np.arange(100, 105))
    np.testing.assert_array_equal(histories[0], dataset.data_x[:3])
    np.testing.assert_array_equal(futures[0], dataset.data_y[3:5])


def test_causal_neighbors_require_complete_window_before_query():
    corpus = np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32)
    query = np.asarray([[2.0], [2.0]], dtype=np.float32)
    corpus_starts = np.asarray([0, 5, 10])
    query_starts = np.asarray([10, 20])

    indices, distances = causal_topk_neighbors(
        corpus,
        query,
        corpus_starts,
        query_starts,
        window_span=10,
        topk=2,
    )

    assert indices[0, 0] == 0
    assert indices[0, 1] == -1
    assert set(indices[1].tolist()) == {1, 2}
    assert np.isinf(distances[0, 1])


def test_random_neighbors_use_same_causal_pool():
    corpus_starts = np.asarray([0, 5, 10, 15])
    query_starts = np.asarray([10, 21])
    chosen = random_causal_neighbors(corpus_starts, query_starts, window_span=10, topk=3, seed=7)
    assert np.all(chosen[0] == 0)
    assert np.all(np.isin(chosen[1], [0, 1, 2]))


def test_alignment_uses_history_statistics_not_future_statistics():
    query_history = np.asarray([[[10.0], [12.0]]], dtype=np.float32)
    corpus_history = np.asarray([[[0.0], [2.0]]], dtype=np.float32)
    corpus_future = np.asarray([[[4.0], [6.0]]], dtype=np.float32)
    pred, counts = align_and_average_neighbor_futures(
        query_history,
        corpus_history,
        corpus_future,
        np.asarray([[0]], dtype=np.int64),
    )

    # Neighbor history mean/std are 1/1 and query history mean/std are 11/1.
    np.testing.assert_allclose(pred[0, :, 0], [14.0, 16.0])
    np.testing.assert_array_equal(counts, [1])


def test_tail_detector_features_are_finite_and_history_only():
    histories = np.arange(2 * 12 * 3, dtype=np.float32).reshape(2, 12, 3)
    features, names = build_tail_detector_features(histories, pred_len=4, seasonal_lag=6)

    assert features.shape == (2, 16 * 3)
    assert features.shape[1] == len(names)
    assert np.all(np.isfinite(features))
    assert "proxy_forecast_disagreement.ch2" in names


def test_future_consistency_filter_selects_compatible_training_neighbor():
    histories = np.asarray(
        [
            [[0.0], [1.0]],
            [[0.0], [1.0]],
            [[0.0], [1.0]],
        ],
        dtype=np.float32,
    )
    futures = np.asarray(
        [
            [[2.0], [3.0]],
            [[10.0], [10.0]],
            [[2.2], [3.2]],
        ],
        dtype=np.float32,
    )
    neighbor_rows = np.asarray([[1, 2], [0, 2], [0, 1]], dtype=np.int64)

    synthetic_x, synthetic_y, metadata = synthesize_aligned_neighbor_mix(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbor_rows,
        alpha=0.1,
        selection="future_consistent",
    )

    assert metadata["chosen_neighbor_rows"].tolist() == [2]
    np.testing.assert_allclose(synthetic_x[0], histories[0])
    np.testing.assert_allclose(synthetic_y[0, :, 0], [2.02, 3.02], atol=1.0e-6)
    assert metadata["future_consistency"][0] < 1.0


def test_level_shifted_target_preserves_seed_residual_path():
    histories = np.asarray([[[0.0], [1.0], [0.0]], [[0.0], [0.0], [1.0]]], dtype=np.float32)
    futures = np.asarray([[[2.0], [3.0]], [[2.0], [3.0]]], dtype=np.float32)
    neighbor_rows = np.asarray([[1], [0]], dtype=np.int64)

    synthetic_x, synthetic_y, _ = synthesize_aligned_neighbor_mix(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbor_rows,
        alpha=0.2,
        selection="nearest_history",
        target_mode="level_shifted_seed",
    )

    level_shift = synthetic_x[0, -1, 0] - histories[0, -1, 0]
    np.testing.assert_allclose(synthetic_y[0, :, 0], futures[0, :, 0] + level_shift)


def test_transition_graft_keeps_seed_prefix_and_donor_future_coherent():
    histories = np.asarray(
        [
            [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]],
            [[10.0], [11.0], [12.0], [14.0], [17.0], [21.0]],
        ],
        dtype=np.float32,
    )
    futures = np.asarray(
        [
            [[6.0], [7.0]],
            [[26.0], [32.0]],
        ],
        dtype=np.float32,
    )
    neighbors = np.asarray([[1], [0]], dtype=np.int64)

    synthetic_x, synthetic_y, metadata = synthesize_retrieved_transition_graft(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbors,
        splice_fraction=0.5,
        blend_steps=2,
        selection="nearest_history",
        scale_ratio_min=1.0,
        scale_ratio_max=1.0,
    )

    # splice index is 2: the seed prefix remains exact and the donor path is
    # level-aligned there. The final blend position reaches the donor exactly.
    np.testing.assert_array_equal(synthetic_x[0, :3], histories[0, :3])
    np.testing.assert_allclose(synthetic_x[0, 4:, 0], [7.0, 11.0])
    np.testing.assert_allclose(synthetic_y[0, :, 0], [16.0, 22.0])
    assert metadata["chosen_neighbor_rows"].tolist() == [1]
    assert metadata["splice_index"].tolist() == [2]


def test_transition_graft_diverse_selection_expands_future_not_label_noise():
    histories = np.asarray(
        [
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
        ],
        dtype=np.float32,
    )
    futures = np.asarray(
        [
            [[4.0], [5.0]],
            [[4.1], [5.1]],
            [[8.0], [12.0]],
        ],
        dtype=np.float32,
    )
    neighbors = np.asarray([[1, 2], [0, 2], [0, 1]], dtype=np.int64)

    _, consistent_y, consistent_meta = synthesize_retrieved_transition_graft(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbors,
        splice_fraction=0.5,
        blend_steps=1,
        selection="future_consistent",
        scale_ratio_min=1.0,
        scale_ratio_max=1.0,
    )
    _, diverse_y, diverse_meta = synthesize_retrieved_transition_graft(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbors,
        splice_fraction=0.5,
        blend_steps=1,
        selection="future_diverse",
        scale_ratio_min=1.0,
        scale_ratio_max=1.0,
    )

    assert consistent_meta["chosen_neighbor_rows"].tolist() == [1]
    assert diverse_meta["chosen_neighbor_rows"].tolist() == [2]
    np.testing.assert_allclose(consistent_y[0], futures[1])
    np.testing.assert_allclose(diverse_y[0], futures[2])
    assert diverse_meta["normalized_future_rms_from_seed"][0] > consistent_meta[
        "normalized_future_rms_from_seed"
    ][0]


def test_transition_graft_uses_corpus_scale_floor_for_flat_seed_channels():
    histories = np.asarray(
        [
            [[1.0], [1.0], [1.0], [1.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [2.0], [4.0], [6.0]],
        ],
        dtype=np.float32,
    )
    futures = np.asarray(
        [[[1.0], [1.0]], [[4.0], [5.0]], [[8.0], [10.0]]], dtype=np.float32
    )
    neighbors = np.asarray([[1, 2], [0, 2], [0, 1]], dtype=np.int64)

    _, _, metadata = synthesize_retrieved_transition_graft(
        histories,
        futures,
        seed_rows=np.asarray([0]),
        neighbor_rows=neighbors,
        splice_fraction=0.5,
        blend_steps=1,
        selection="future_diverse",
        history_scale_floor_quantile=0.5,
    )

    assert metadata["history_scale_floor"][0, 0] > 0.5
    assert metadata["transition_distance_from_seed"][0] < 20.0
    assert metadata["splice_step_ratio"][0] < 20.0


def test_balanced_transition_selection_avoids_reusing_available_donor():
    histories = np.asarray(
        [
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
        ],
        dtype=np.float32,
    )
    futures = np.asarray(
        [[[4.0], [5.0]], [[4.0], [5.0]], [[8.0], [12.0]], [[6.0], [8.0]]],
        dtype=np.float32,
    )
    neighbors = np.asarray(
        [[2, 3], [2, 3], [0, 1], [0, 1]], dtype=np.int64
    )

    _, _, metadata = synthesize_retrieved_transition_graft(
        histories,
        futures,
        seed_rows=np.asarray([0, 1]),
        neighbor_rows=neighbors,
        splice_fraction=0.5,
        blend_steps=1,
        selection="future_diverse_balanced",
        scale_ratio_min=1.0,
        scale_ratio_max=1.0,
    )

    assert metadata["chosen_neighbor_rows"].tolist() == [2, 3]
    assert metadata["chosen_donor_prior_usage"].tolist() == [0, 0]
