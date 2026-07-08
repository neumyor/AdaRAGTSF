from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.calibrate_selector_policy import calibrate_and_export


def _write_bundle(root: Path, split: str, pred: np.ndarray, true: np.ndarray, indices: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{split}_pred.npy", pred.astype(np.float32))
    np.save(root / f"{split}_true.npy", true.astype(np.float32))
    np.save(root / f"{split}_indices.npy", indices.astype(np.int64))


def _write_scores(path: Path, indices: np.ndarray, good: np.ndarray, bad: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        query_indices=indices.astype(np.int64),
        good=good.astype(np.float32),
        bad=bad.astype(np.float32),
    )


def test_calibrate_selector_policy_exports_percent_specific_choice(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    cal_score = tmp_path / "cal.npz"
    test_score = tmp_path / "test.npz"
    out_score = tmp_path / "out.npz"

    idx = np.arange(10, dtype=np.int64)
    true = np.zeros((10, 1, 1), dtype=np.float32)
    base = np.arange(10, dtype=np.float32).reshape(-1, 1, 1)
    retr_values = np.arange(10, dtype=np.float32)
    retr_values[-2:] -= 4.0
    retr = retr_values.reshape(-1, 1, 1)
    _write_bundle(baseline, "val", base, true, idx)
    _write_bundle(retrieval, "val", retr, true, idx)
    _write_bundle(baseline, "test", base, true, idx)
    _write_bundle(retrieval, "test", retr, true, idx)

    good = np.arange(10, dtype=np.float32)
    bad = good[::-1]
    _write_scores(cal_score, idx, good, bad)
    _write_scores(test_score, idx, good, bad)

    report = calibrate_and_export(
        dataset="toy",
        calibration_score_file=cal_score,
        test_score_file=test_score,
        baseline_results=baseline,
        retrieval_results=retrieval,
        calibration_split="val",
        test_split="test",
        metric="mae",
        percents=[20],
        candidate_selectors=["good", "bad"],
        output_score_file=out_score,
    )

    assert report["chosen_by_percent"][20]["selector"] == "good"
    payload = np.load(out_score, allow_pickle=False)
    assert "calibrated_gap_top20" in payload.files
    assert np.array_equal(payload["calibrated_gap_top20"], good)
