import numpy as np

from tools.run_hard_augmented_only_poc import (
    choose_checkpoint,
    evaluation_masks,
    forecast_metrics,
)


def test_choose_checkpoint_uses_development_detected_hard_and_breaks_ties_early():
    curves = {
        "100": {"development": {"detected_hard": {"mae": 0.4}}},
        "50": {"development": {"detected_hard": {"mae": 0.4}}},
        "200": {"development": {"detected_hard": {"mae": 0.5}}},
    }

    assert choose_checkpoint(curves) == 50


def test_evaluation_masks_separate_oracle_and_detected_hard():
    segment = np.asarray([True, True, True, True, False])
    detected = np.asarray([True, False, False, False, True])
    masks = evaluation_masks(
        np.asarray([0.1, 0.9, 0.2, 0.8, 5.0]), segment, detected, 25.0
    )

    np.testing.assert_array_equal(masks["hard"], [False, True, False, False, False])
    np.testing.assert_array_equal(masks["normal"], [True, False, True, True, False])
    np.testing.assert_array_equal(masks["detected_hard"], [True, False, False, False, False])


def test_forecast_metrics_reports_requested_subsets():
    prediction = np.asarray([[[0.0]], [[2.0]]], dtype=np.float32)
    target = np.asarray([[[1.0]], [[0.0]]], dtype=np.float32)
    metrics = forecast_metrics(
        prediction,
        target,
        {
            "all": np.asarray([True, True]),
            "hard": np.asarray([False, True]),
        },
    )

    assert metrics["all"]["mae"] == 1.5
    assert metrics["all"]["mse"] == 2.5
    assert metrics["hard"]["mae"] == 2.0
