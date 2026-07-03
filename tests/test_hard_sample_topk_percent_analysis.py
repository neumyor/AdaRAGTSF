from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools.hard_sample_topk_percent_analysis import analyze, load_difficulty


def _write_result_bundle(result_dir: Path, pred: np.ndarray, true: np.ndarray, indices: np.ndarray) -> None:
    result_dir.mkdir(parents=True)
    np.save(result_dir / "test_pred.npy", pred.astype(np.float32))
    np.save(result_dir / "test_true.npy", true.astype(np.float32))
    np.save(result_dir / "test_indices.npy", indices.astype(np.int64))


def test_load_difficulty_supports_index_value_and_dense_formats(tmp_path: Path) -> None:
    indexed = tmp_path / "indexed.npy"
    dense = tmp_path / "dense.npy"

    np.save(indexed, np.array([[10, 0.7], [20, 0.2]], dtype=np.float32))
    np.save(dense, np.array([0.1, 0.9], dtype=np.float32))

    assert load_difficulty(indexed) == {10: pytest.approx(0.7), 20: pytest.approx(0.2)}
    assert load_difficulty(dense) == {0: pytest.approx(0.1), 1: pytest.approx(0.9)}


def test_analyze_reports_overall_and_hard_bucket_improvements(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    retrieval_dir = tmp_path / "retrieval"
    difficulty_file = tmp_path / "difficulty.npy"

    true = np.zeros((4, 1, 1), dtype=np.float32)
    baseline_pred = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32).reshape(4, 1, 1)
    retrieval_pred = np.array([2.0, 2.0, 3.0, 0.5], dtype=np.float32).reshape(4, 1, 1)
    indices = np.array([10, 20, 30, 40], dtype=np.int64)
    difficulty = np.array(
        [
            [10, 0.9],
            [20, 0.8],
            [30, 0.2],
            [40, 0.1],
        ],
        dtype=np.float32,
    )

    _write_result_bundle(baseline_dir, baseline_pred, true, indices)
    _write_result_bundle(retrieval_dir, retrieval_pred, true, indices)
    np.save(difficulty_file, difficulty)

    result = analyze(
        dataset="toy",
        baseline_results=baseline_dir,
        retrieval_results=retrieval_dir,
        difficulty_file=difficulty_file,
        percents=[50, 100],
    )

    assert result["dataset"] == "toy"
    assert result["total_aligned_samples"] == 4
    assert result["overall"]["backbone_mae"] == pytest.approx(2.5)
    assert result["overall"]["retrieval_mae"] == pytest.approx(1.875)
    assert result["overall"]["mae_improvement_pct"] == pytest.approx(25.0)

    top50 = result["topk_percent_results"][0]
    assert top50["top_percent"] == 50
    assert top50["num_samples"] == 2
    assert top50["backbone_mae"] == pytest.approx(3.5)
    assert top50["retrieval_mae"] == pytest.approx(2.0)
    assert top50["mae_improvement_pct"] == pytest.approx(42.8571428571)


def test_analyze_fails_when_no_samples_align(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    retrieval_dir = tmp_path / "retrieval"
    difficulty_file = tmp_path / "difficulty.npy"

    true = np.zeros((1, 1, 1), dtype=np.float32)
    _write_result_bundle(baseline_dir, true, true, np.array([1]))
    _write_result_bundle(retrieval_dir, true, true, np.array([2]))
    np.save(difficulty_file, np.array([[3, 1.0]], dtype=np.float32))

    with pytest.raises(RuntimeError, match="No aligned samples"):
        analyze(
            dataset="toy",
            baseline_results=baseline_dir,
            retrieval_results=retrieval_dir,
            difficulty_file=difficulty_file,
            percents=[10],
        )
