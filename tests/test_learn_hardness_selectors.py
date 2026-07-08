from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.learn_hardness_selectors import learn_and_export


def _write_bundle(root: Path, split: str, pred: np.ndarray, true: np.ndarray, indices: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{split}_pred.npy", pred.astype(np.float32))
    np.save(root / f"{split}_true.npy", true.astype(np.float32))
    np.save(root / f"{split}_indices.npy", indices.astype(np.int64))


def _write_scores(path: Path, indices: np.ndarray, base: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        query_indices=indices.astype(np.int64),
        true_error=base.astype(np.float32),
        ts_hardness=base.astype(np.float32),
        ts_local_risk=base.astype(np.float32),
        ts_novelty=(1.0 - base).astype(np.float32),
        ts_n_eff=np.full_like(base, 8.0, dtype=np.float32),
        raw_local_risk=base.astype(np.float32),
        raw_novelty=(1.0 - base).astype(np.float32),
    )


def test_learn_hardness_selectors_exports_learned_scores(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    cal_score = tmp_path / "scores" / "val.npz"
    test_score = tmp_path / "scores" / "test.npz"
    out_score = tmp_path / "out" / "test_learned.npz"

    val_idx = np.arange(20, dtype=np.int64)
    test_idx = np.arange(100, 120, dtype=np.int64)
    val_true = np.zeros((20, 1, 1), dtype=np.float32)
    test_true = np.zeros((20, 1, 1), dtype=np.float32)
    val_base = np.linspace(0.1, 1.0, 20, dtype=np.float32)
    test_base = np.linspace(0.2, 1.1, 20, dtype=np.float32)
    val_retr = val_base * 0.8
    test_retr = test_base * 0.8

    _write_bundle(baseline, "val", val_base.reshape(-1, 1, 1), val_true, val_idx)
    _write_bundle(retrieval, "val", val_retr.reshape(-1, 1, 1), val_true, val_idx)
    _write_bundle(baseline, "test", test_base.reshape(-1, 1, 1), test_true, test_idx)
    _write_bundle(retrieval, "test", test_retr.reshape(-1, 1, 1), test_true, test_idx)
    _write_scores(cal_score, val_idx, val_base)
    _write_scores(test_score, test_idx, test_base)

    report = learn_and_export(
        dataset="toy",
        calibration_score_file=cal_score,
        test_score_file=test_score,
        baseline_results=baseline,
        retrieval_results=retrieval,
        calibration_split="val",
        test_split="test",
        metric="mae",
        output_score_file=out_score,
    )

    payload = np.load(out_score, allow_pickle=False)
    assert "learned_error_ridge" in payload.files
    assert "learned_gain_ridge" in payload.files
    assert "learned_benefit_blend" in payload.files
    assert payload["query_indices"].tolist() == test_idx.tolist()
    assert report["test"]["num_samples"] == 20
    assert report["selector_quality"]["learned_error_ridge"]["spearman_error"] > 0.9
