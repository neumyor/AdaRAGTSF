from __future__ import annotations

import numpy as np

from tools.ts_hardness_utils import (
    TSHardnessConfig,
    estimate_ts_hardness,
    evaluate_hardness_scores,
)


def _sine_windows(amplitudes: np.ndarray, length: int = 48, channels: int = 2) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, length, dtype=np.float32)
    rows = []
    for amp in amplitudes.astype(np.float32):
        base = amp * np.sin(t)
        ch = [base]
        if channels > 1:
            ch.append(0.5 * amp * np.cos(t + 0.2))
        while len(ch) < channels:
            ch.append(base * (1.0 + 0.05 * len(ch)))
        rows.append(np.stack(ch[:channels], axis=-1))
    return np.stack(rows, axis=0).astype(np.float32)


def test_ts_hardness_tracks_local_model_specific_losses() -> None:
    ref_amp = np.linspace(0.5, 3.0, 80, dtype=np.float32)
    qry_amp = np.linspace(0.6, 2.9, 24, dtype=np.float32)
    ref_windows = _sine_windows(ref_amp)
    qry_windows = _sine_windows(qry_amp)

    # Simulate a model whose error increases on high-amplitude regimes.
    ref_loss = np.square(ref_amp - ref_amp.min()).astype(np.float32)
    true_query_error = np.square(qry_amp - ref_amp.min()).astype(np.float32)

    cfg = TSHardnessConfig(topk=8, raw_points=24, acf_lags=8, freq_bins=8, trend_points=8)
    result = estimate_ts_hardness(ref_windows, ref_loss, qry_windows, cfg)
    metrics = evaluate_hardness_scores(
        {"ts_hardness": result.score, "local_risk": result.local_risk},
        true_query_error,
        top_percents=[25],
    )

    assert result.score.shape == (qry_amp.shape[0],)
    assert result.neighbor_indices.shape == (qry_amp.shape[0], 8)
    assert np.all(result.n_eff >= 1.0)
    assert metrics["ts_hardness"]["spearman"] > 0.9
    assert metrics["local_risk"]["top25_precision_at_k"] >= 0.8


def test_ts_hardness_rejects_misaligned_reference_losses() -> None:
    windows = _sine_windows(np.linspace(1.0, 2.0, 5, dtype=np.float32))
    try:
        estimate_ts_hardness(windows, np.ones(4, dtype=np.float32), windows)
    except ValueError as exc:
        assert "reference_windows and reference_losses" in str(exc)
    else:
        raise AssertionError("Expected misaligned reference losses to fail")
