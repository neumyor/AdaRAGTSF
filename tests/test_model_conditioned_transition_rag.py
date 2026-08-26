import numpy as np

from tools.run_model_conditioned_transition_rag import (
    conditional_transition_coverage,
    normalized_transitions,
    reorder_neighbors_by_novelty,
    temporal_masks,
    train_transition_novelty,
    validation_risk_score,
)
from tools.tail_synthesis_utils import synthesize_retrieved_transition_graft


def test_temporal_masks_keep_confirmation_separate():
    masks = temporal_masks(1000, 0.5, 120)
    assert masks["development"].sum() == 440
    assert masks["confirmation"].sum() == 440
    assert not np.any(masks["development"] & masks["confirmation"])


def test_normalized_transition_is_relative_to_last_history_value():
    histories = np.asarray([[[0.0], [1.0], [2.0]]], dtype=np.float32)
    futures = np.asarray([[[3.0], [4.0]]], dtype=np.float32)
    transition = normalized_transitions(
        histories, futures, np.asarray([1.0], dtype=np.float32)
    )
    np.testing.assert_allclose(transition, [[1.0, 2.0]])


def test_train_transition_novelty_uses_only_supplied_neighbors():
    transitions = np.asarray([[0.0], [0.0], [0.0], [3.0]], dtype=np.float32)
    neighbors = np.asarray(
        [[-1, -1], [0, -1], [0, 1], [1, 2]], dtype=np.int64
    )
    novelty, counts = train_transition_novelty(transitions, neighbors, minimum_neighbors=2)
    assert np.isnan(novelty[0]) and np.isnan(novelty[1])
    assert novelty[2] == 0.0
    assert novelty[3] == 3.0
    np.testing.assert_array_equal(counts, [0, 1, 2, 2])


def test_reorder_neighbors_puts_most_novel_valid_donor_first():
    neighbors = np.asarray(
        [[-1, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, 2]], dtype=np.int64
    )
    novelty = np.asarray([np.nan, 0.2, 0.8, 1.0], dtype=np.float32)
    reordered, chosen = reorder_neighbors_by_novelty(
        neighbors, novelty, np.asarray([3], dtype=np.int64)
    )
    assert chosen[0] == 2
    np.testing.assert_array_equal(reordered[3, :2], [2, 1])


def test_validation_risk_depends_only_on_embeddings_and_train_novelty():
    train = np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32)
    query = np.asarray([[0.1], [1.9]], dtype=np.float32)
    novelty = np.asarray([0.1, 0.5, 1.0], dtype=np.float32)
    score, demand, distance = validation_risk_score(
        train, query, novelty, neighbors=2, distance_weight=0.5
    )
    assert score.shape == demand.shape == distance.shape == (2,)
    assert np.all(np.isfinite(score))
    assert demand[1] > demand[0]


def test_exact_added_transition_reduces_conditional_coverage_gap():
    reference_z = np.asarray([[0.0], [2.0]], dtype=np.float32)
    reference_t = np.asarray([[0.0], [0.0]], dtype=np.float32)
    query_z = np.asarray([[1.0]], dtype=np.float32)
    query_t = np.asarray([[2.0]], dtype=np.float32)
    before = conditional_transition_coverage(
        reference_z, reference_t, query_z, query_t, neighbors=2
    )
    after = conditional_transition_coverage(
        np.concatenate([reference_z, query_z]),
        np.concatenate([reference_t, query_t]),
        query_z,
        query_t,
        neighbors=2,
    )
    assert after[0] == 0.0
    assert after[0] < before[0]


def test_transition_graft_scale_floor_has_dataset_level_safeguard():
    steps = np.arange(8, dtype=np.float32)
    histories = np.zeros((6, 8, 5), dtype=np.float32)
    histories[:, :, 1:] = steps[None, :, None]
    futures = np.zeros((6, 2, 5), dtype=np.float32)
    futures[:, :, 1:] = np.asarray([8.0, 9.0], dtype=np.float32)[None, :, None]
    neighbors = np.full((6, 2), -1, dtype=np.int64)
    neighbors[5] = [3, 4]
    _, _, metadata = synthesize_retrieved_transition_graft(
        histories,
        futures,
        np.asarray([5]),
        neighbors,
        splice_fraction=0.5,
        blend_steps=2,
        selection="nearest_history",
        history_scale_floor_quantile=0.2,
    )
    assert metadata["history_scale_floor"][0, 0] > 0.1
