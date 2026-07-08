from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.augment_scores_with_prediction_delta import augment_score_file


def _write_pred_bundle(root: Path, split: str, pred: np.ndarray, indices: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{split}_pred.npy", pred.astype(np.float32))
    np.save(root / f"{split}_indices.npy", indices.astype(np.int64))


def test_augment_scores_with_prediction_delta_aligns_by_index(tmp_path: Path) -> None:
    score_file = tmp_path / "scores.npz"
    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    output = tmp_path / "augmented.npz"

    score_indices = np.array([20, 10], dtype=np.int64)
    np.savez(score_file, query_indices=score_indices, ts_hardness=np.array([0.2, 0.1], dtype=np.float32))
    _write_pred_bundle(
        baseline,
        "test",
        np.array([[[1.0]], [[5.0]]], dtype=np.float32),
        np.array([10, 20], dtype=np.int64),
    )
    _write_pred_bundle(
        retrieval,
        "test",
        np.array([[[0.0]], [[3.0]]], dtype=np.float32),
        np.array([10, 20], dtype=np.int64),
    )

    summary = augment_score_file(score_file, baseline, retrieval, "test", output)
    payload = np.load(output, allow_pickle=False)

    assert summary["num_samples"] == 2.0
    assert payload["pred_delta_mae"].tolist() == [2.0, 1.0]
    assert payload["pred_delta_mse"].tolist() == [4.0, 1.0]
