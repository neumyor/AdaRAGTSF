from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.compare_retrieval_gain_by_hardness import analyze


def _write_bundle(path: Path, pred: np.ndarray, true: np.ndarray, indices: np.ndarray) -> None:
    path.mkdir(parents=True)
    np.save(path / "test_pred.npy", pred.astype(np.float32))
    np.save(path / "test_true.npy", true.astype(np.float32))
    np.save(path / "test_indices.npy", indices.astype(np.int64))


def test_compare_retrieval_gain_by_hardness_reports_bucket_gains(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    retrieval_dir = tmp_path / "retrieval"
    score_file = tmp_path / "scores.npz"

    true = np.zeros((4, 1, 1), dtype=np.float32)
    baseline_pred = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32).reshape(4, 1, 1)
    retrieval_pred = np.array([2.0, 2.0, 2.5, 0.5], dtype=np.float32).reshape(4, 1, 1)
    indices = np.array([10, 20, 30, 40], dtype=np.int64)
    _write_bundle(baseline_dir, baseline_pred, true, indices)
    _write_bundle(retrieval_dir, retrieval_pred, true, indices)
    np.savez(
        score_file,
        query_indices=indices,
        ts_hardness=np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32),
        raw_local_risk=np.array([0.8, 0.7, 0.3, 0.2], dtype=np.float32),
    )

    result = analyze(
        dataset="toy",
        baseline_results=baseline_dir,
        retrieval_results=retrieval_dir,
        hardness_score_file=score_file,
        split="test",
        metric="mae",
        percents=[50],
        selectors=["ts_hardness", "oracle_true_error", "oracle_gain", "oracle_error_gain"],
    )

    assert result["overall"]["mae_improvement_pct"] == 30.0
    ts_top50 = result["selectors"]["ts_hardness"][0]
    oracle_top50 = result["selectors"]["oracle_true_error"][0]
    gain_top50 = result["selectors"]["oracle_gain"][0]
    error_gain_top50 = result["selectors"]["oracle_error_gain"][0]
    assert ts_top50["num_samples"] == 2
    assert ts_top50["mae_improvement_pct"] > result["overall"]["mae_improvement_pct"]
    assert ts_top50["oracle_recall_at_same_k"] == 1.0
    assert oracle_top50["oracle_jaccard"] == 1.0
    assert gain_top50["mae_improvement_pct"] > 0.0
    assert error_gain_top50["mae_improvement_pct"] > 0.0
