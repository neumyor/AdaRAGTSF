import numpy as np

from tools.run_hard_specialist_routing_poc import (
    development_calibrated_risk,
    hysteresis_gate,
    route_prediction,
)


def test_development_calibrated_risk_uses_only_reference_distribution():
    development = np.asarray([True, True, False])
    score = development_calibrated_risk(
        [np.asarray([1.0, 2.0, 100.0]), np.asarray([2.0, 1.0, 100.0])],
        development,
    )

    assert score[2] == 1.0
    assert score[0] < 1.0
    assert score[1] < 1.0


def test_hysteresis_gate_preserves_state_between_thresholds():
    gate = hysteresis_gate(np.asarray([0.2, 0.9, 0.7, 0.4, 0.8]), on=0.8, off=0.5)

    np.testing.assert_array_equal(gate, [False, True, True, False, True])


def test_route_prediction_leaves_inactive_rows_exactly_unchanged():
    base = np.zeros((3, 2, 1), dtype=np.float32)
    specialist = np.ones_like(base)
    output = route_prediction(base, specialist, np.asarray([False, True, False]), 0.1)

    np.testing.assert_array_equal(output[[0, 2]], base[[0, 2]])
    np.testing.assert_allclose(output[1], 0.1)
