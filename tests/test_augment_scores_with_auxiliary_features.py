from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.augment_scores_with_auxiliary_features import augment


def _write_bundle(root: Path, split: str, n: int, pred_len: int = 2, channels: int = 2) -> None:
    root.mkdir(parents=True, exist_ok=True)
    indices = np.arange(n, dtype=np.int64)
    pred = np.ones((n, pred_len, channels), dtype=np.float32)
    true = np.zeros_like(pred)
    np.save(root / f"{split}_pred.npy", pred)
    np.save(root / f"{split}_true.npy", true)
    np.save(root / f"{split}_indices.npy", indices)
    np.save(root / f"{split}_neighbor_hist.npy", np.zeros((n, 4, channels), dtype=np.float32))
    np.save(root / f"{split}_neighbor_fut.npy", np.ones((n, pred_len, channels), dtype=np.float32))


def test_augment_scores_with_auxiliary_features_adds_expected_keys(tmp_path: Path) -> None:
    rows = 40
    csv_path = tmp_path / "toy.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=rows, freq="h"),
            "a": np.linspace(0.0, 1.0, rows),
            "OT": np.linspace(1.0, 2.0, rows),
        }
    ).to_csv(csv_path, index=False)

    score_file = tmp_path / "scores.npz"
    query_indices = np.arange(3, dtype=np.int64)
    base = np.linspace(0.1, 0.3, 3, dtype=np.float32)
    np.savez(
        score_file,
        query_indices=query_indices,
        ts_hardness=base,
        ts_local_risk=base,
        ts_novelty=base,
        ts_n_eff=np.ones_like(base),
        raw_local_risk=base,
        raw_novelty=base,
        pred_delta_mae=base,
        pred_delta_mse=base,
    )

    baseline = tmp_path / "baseline"
    retrieval = tmp_path / "retrieval"
    _write_bundle(baseline, "test", n=3)
    _write_bundle(retrieval, "test", n=3)
    out = tmp_path / "scores_aux.npz"
    summary = augment(
        argparse.Namespace(
            score_file=score_file,
            dataset_kind="custom",
            csv_path=csv_path,
            seq_len=4,
            pred_len=2,
            split="test",
            target="OT",
            baseline_results=baseline,
            retrieval_results=retrieval,
            output=out,
        )
    )

    payload = np.load(out, allow_pickle=False)
    assert summary["num_features_added"] == 48.0
    assert "time_pred_start_hour_sin" in payload.files
    assert "regime_recent_shift_abs_mean" in payload.files
    assert "channel_pred_delta_mae_max" in payload.files
    assert "neighbor_hist_mae" in payload.files
    assert "rb_delta_to_neighbor_alignment" in payload.files
    assert payload["time_pred_start_hour_sin"].shape == (3,)
