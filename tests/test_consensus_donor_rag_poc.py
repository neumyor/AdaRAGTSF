import numpy as np
import pytest

from tools.run_consensus_donor_rag_poc import (
    donor_screen_metrics,
    high_risk_rows,
    single_donor_neighbors,
)


def test_high_risk_rows_selects_largest_values():
    rows = high_risk_rows(np.asarray([0.1, 0.9, 0.2, 0.8, 0.3]), 40.0)

    assert set(rows.tolist()) == {1, 3}


def test_donor_screen_reports_fold_wins_and_relative_improvement():
    time = [np.asarray([2.0, 2.0]), np.asarray([1.0]), np.asarray([3.0])]
    consensus = [np.asarray([1.0, 1.0]), np.asarray([0.5]), np.asarray([4.0])]
    rarity = [np.asarray([5.0]), np.asarray([5.0]), np.asarray([5.0])]

    result = donor_screen_metrics(time, consensus, rarity)

    assert result["positive_folds_vs_time"] == 2
    assert result["consensus_improvement_vs_time_pct"] > 0.0
    assert result["consensus_improvement_vs_rarity_pct"] > 0.0


def test_single_donor_neighbors_enforces_strict_time_order():
    neighbors = single_donor_neighbors(
        6, np.asarray([3, 5]), np.asarray([1, 4])
    )

    assert neighbors.shape == (6, 1)
    np.testing.assert_array_equal(neighbors[[3, 5], 0], [1, 4])
    assert np.all(neighbors[[0, 1, 2, 4], 0] == -1)

    with pytest.raises(ValueError, match="strictly earlier"):
        single_donor_neighbors(6, np.asarray([3]), np.asarray([3]))
