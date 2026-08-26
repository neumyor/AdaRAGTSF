import numpy as np
import pandas as pd
import torch

from tools.run_time_aware_transition_backtest import (
    calendar_features,
    choose_donor_from_prototype,
    mc_dropout_predictions,
    past_only_standardize,
    time_aware_neighbor_rows,
    timestamp_hours,
)


class _DropoutForecast(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, histories, *_):
        return self.dropout(histories[:, :2, :])


def test_calendar_features_are_periodic_and_finite():
    timestamps = pd.DatetimeIndex(
        ["2020-01-06 03:00:00", "2020-01-13 03:00:00", "2020-01-06 15:00:00"]
    )
    features = calendar_features(timestamps)

    assert features.shape == (3, 6)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(features[0, :4], features[1, :4], atol=1.0e-6)
    assert not np.allclose(features[0, :2], features[2, :2])


def test_timestamp_hours_respects_real_time_distance():
    timestamps = pd.DatetimeIndex(
        ["2020-01-01 00:00:00", "2020-01-01 01:00:00", "2020-01-02 01:00:00"]
    )
    hours = timestamp_hours(timestamps)

    np.testing.assert_allclose(np.diff(hours), [1.0, 24.0])


def test_past_only_scaling_does_not_use_future_values():
    series = np.asarray([[0.0], [2.0], [1000.0]], dtype=np.float32)
    values = np.asarray([[[0.0]], [[2.0]], [[1000.0]]], dtype=np.float32)

    (scaled,), mean, std = past_only_standardize(series, 2, values)

    np.testing.assert_allclose(mean, [1.0])
    np.testing.assert_allclose(std, [1.0])
    np.testing.assert_allclose(scaled[:, 0, 0], [-1.0, 1.0, 999.0])


def test_mc_dropout_is_reproducible_with_explicit_seed():
    histories = np.ones((5, 4, 2), dtype=np.float32)
    model = _DropoutForecast()

    mean_a, std_a = mc_dropout_predictions(model, histories, 4, 3, seed=123)
    mean_b, std_b = mc_dropout_predictions(model, histories, 4, 3, seed=123)

    np.testing.assert_array_equal(mean_a, mean_b)
    np.testing.assert_array_equal(std_a, std_b)


def test_time_reranking_can_prefer_calendar_and_recent_match():
    reference_embedding = np.asarray([[0.0], [0.01], [0.02]], dtype=np.float32)
    query_embedding = np.asarray([[0.0]], dtype=np.float32)
    reference_calendar = np.asarray(
        [[-1.0, -1.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32
    )
    query_calendar = np.asarray([[0.0, 0.0]], dtype=np.float32)
    reference_hours = np.asarray([0.0, 10.0, 99.0])
    query_hours = np.asarray([100.0])

    latent_rows, time_rows, _, _ = time_aware_neighbor_rows(
        reference_embedding,
        query_embedding,
        reference_calendar,
        query_calendar,
        reference_hours,
        query_hours,
        candidates=3,
        selected=1,
        calendar_weight=1.0,
        recency_weight=2.0,
    )

    assert latent_rows[0, 0] == 0
    assert time_rows[0, 0] == 2


def test_choose_donor_uses_target_prototype_within_candidate_pool():
    candidates = np.asarray([[0, 1, 2], [2, 1, 0]], dtype=np.int64)
    transitions = np.asarray([[0.0, 0.0], [2.0, 2.0], [5.0, 5.0]], dtype=np.float32)
    prototypes = np.asarray([[1.8, 2.1], [4.9, 5.2]], dtype=np.float32)

    rows, chosen = choose_donor_from_prototype(candidates, transitions, prototypes)

    np.testing.assert_array_equal(rows, [1, 2])
    np.testing.assert_allclose(chosen, transitions[rows])
