from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.calibrate_feature_group_policy import calibrate_and_export


def _write_bundle(root: Path, split: str, pred: np.ndarray, true: np.ndarray, indices: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{split}_pred.npy", pred.astype(np.float32))
    np.save(root / f"{split}_true.npy", true.astype(np.float32))
    np.save(root / f"{split}_indices.npy", indices.astype(np.int64))


def _write_scores(path: Path, indices: np.ndarray, signal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = signal.astype(np.float32)
    np.savez(
        path,
        query_indices=indices.astype(np.int64),
        ts_hardness=base,
        ts_local_risk=base,
        ts_novelty=1.0 - base,
        ts_n_eff=np.full_like(base, 4.0, dtype=np.float32),
        raw_local_risk=base,
        raw_novelty=1.0 - base,
        pred_delta_mae=base,
        pred_delta_mse=base,
    )


def test_calibrate_feature_group_policy_exports_target_specific_scores(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    cal_score = tmp_path / "scores" / "val.npz"
    test_score = tmp_path / "scores" / "test.npz"
    out_score = tmp_path / "out" / "policy.npz"

    cal_idx = np.arange(12, dtype=np.int64)
    test_idx = np.arange(100, 112, dtype=np.int64)
    true = np.zeros((12, 1, 1), dtype=np.float32)
    base = np.linspace(0.1, 1.2, 12, dtype=np.float32).reshape(-1, 1, 1)
    retr = base.copy()
    retr[-4:] *= 0.5

    for split, idx in (("val", cal_idx), ("test", test_idx)):
        _write_bundle(baseline, split, base, true, idx)
        _write_bundle(retrieval, split, retr, true, idx)

    signal = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    _write_scores(cal_score, cal_idx, signal)
    _write_scores(test_score, test_idx, signal)

    report = calibrate_and_export(
        dataset="toy",
        calibration_score_file=cal_score,
        test_score_file=test_score,
        baseline_results=baseline,
        retrieval_results=retrieval,
        calibration_split="val",
        test_split="test",
        metric="mae",
        percents=[25],
        oracle_targets=["true_error", "gain", "error_gain"],
        selection_fraction=0.5,
        output_score_file=out_score,
    )

    payload = np.load(out_score, allow_pickle=False)
    assert "policy_true_error_top25" in payload.files
    assert "policy_gain_top25" in payload.files
    assert "policy_error_gain_top25" in payload.files
    assert set(report["choices"]) == {"true_error", "gain", "error_gain"}
    assert report["test_evaluation"]["gain"]["25"]["mae_improvement_pct"] > 0.0


def test_calibrate_feature_group_policy_supports_train_select_mode(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    train_score = tmp_path / "scores" / "train.npz"
    val_score = tmp_path / "scores" / "val.npz"
    test_score = tmp_path / "scores" / "test.npz"
    out_score = tmp_path / "out" / "policy_train_select.npz"

    idx = np.arange(12, dtype=np.int64)
    true = np.zeros((12, 1, 1), dtype=np.float32)
    base = np.linspace(0.2, 1.3, 12, dtype=np.float32).reshape(-1, 1, 1)
    retr = base.copy()
    retr[-4:] *= 0.4

    for split, offset in (("train", 0), ("val", 100), ("test", 200)):
        split_idx = idx + offset
        _write_bundle(baseline, split, base, true, split_idx)
        _write_bundle(retrieval, split, retr, true, split_idx)
        _write_scores({"train": train_score, "val": val_score, "test": test_score}[split], split_idx, np.linspace(0, 1, 12, dtype=np.float32))

    report = calibrate_and_export(
        dataset="toy",
        calibration_score_file=val_score,
        policy_train_score_file=train_score,
        policy_select_score_file=val_score,
        test_score_file=test_score,
        baseline_results=baseline,
        retrieval_results=retrieval,
        calibration_split="val",
        test_split="test",
        metric="mae",
        percents=[25],
        oracle_targets=["gain"],
        selection_fraction=0.5,
        output_score_file=out_score,
    )

    payload = np.load(out_score, allow_pickle=False)
    assert report["policy_mode"] == "train_select"
    assert report["num_calibration"] == 24
    assert "policy_gain_top25" in payload.files
