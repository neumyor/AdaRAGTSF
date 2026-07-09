#!/usr/bin/env python3
"""Learn calibrated hard-sample selectors from validation-set outcomes.

The fixed TS-Hardness formula is intentionally deployable, but it can be
misaligned with the bucket where retrieval augmentation actually helps. This
tool learns lightweight calibration models on a labeled calibration split and
exports additional test-set selectors:

- learned_error_ridge: predicts baseline model error.
- learned_gain_ridge: predicts retrieval gain directly.
- learned_gain_positive: predicts whether retrieval improves a sample.
- learned_error_gain_blend: combines predicted error and predicted gain.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.error_metrics_utils import compute_sample_errors


BASE_FEATURE_COLUMNS = [
    "ts_hardness",
    "ts_local_risk",
    "ts_novelty",
    "ts_inv_neff",
    "raw_local_risk",
    "raw_novelty",
]

PREDICTION_DELTA_FEATURE_COLUMNS = [
    "pred_delta_mae",
    "pred_delta_mse",
]

OPTIONAL_FEATURE_GROUPS = {
    "prediction_delta": PREDICTION_DELTA_FEATURE_COLUMNS,
    "timestamp": [
        "time_input_end_hour_sin",
        "time_input_end_hour_cos",
        "time_input_end_dow_sin",
        "time_input_end_dow_cos",
        "time_input_end_month_sin",
        "time_input_end_month_cos",
        "time_pred_start_hour_sin",
        "time_pred_start_hour_cos",
        "time_pred_start_dow_sin",
        "time_pred_start_dow_cos",
        "time_pred_horizon_hour_sin_mean",
        "time_pred_horizon_hour_cos_mean",
        "time_pred_horizon_dow_sin_mean",
        "time_pred_horizon_dow_cos_mean",
    ],
    "position": [
        "pos_split_frac",
        "pos_pred_cross_day",
        "pos_pred_cross_week",
        "pos_pred_cross_month",
        "pos_input_end_hour_to_day_end",
    ],
    "regime": [
        "regime_abs_level_mean",
        "regime_std_mean",
        "regime_slope_abs_mean",
        "regime_diff_std_mean",
        "regime_half_shift_abs_mean",
        "regime_recent_shift_abs_mean",
    ],
    "channel": [
        "channel_input_std_std",
        "channel_input_slope_abs_max",
        "channel_pred_delta_mae_max",
        "channel_pred_delta_mae_std",
        "channel_pred_delta_mse_max",
        "channel_pred_delta_mse_std",
    ],
    "neighbor": [
        "neighbor_hist_mae",
        "neighbor_hist_mse",
        "neighbor_hist_corr",
        "neighbor_fut_mae_to_retrieval_pred",
    ],
    "retrieval_benefit": [
        "rb_neighbor_hist_mae_min",
        "rb_neighbor_hist_mae_mean",
        "rb_neighbor_hist_mae_std",
        "rb_neighbor_fut_std_mean",
        "rb_neighbor_fut_range_mean",
        "rb_neighbor_future_to_base_mae",
        "rb_neighbor_future_to_retrieval_mae",
        "rb_delta_to_neighbor_alignment",
        "rb_delta_neighbor_gap_mae",
        "rb_delta_highfreq_ratio",
        "rb_delta_trend_alignment",
    ],
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Learn calibrated selectors for hard-sample retrieval gains.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--calibration-score-file", required=True, type=Path)
    ap.add_argument("--test-score-file", required=True, type=Path)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--calibration-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument(
        "--feature-groups",
        nargs="+",
        default=["prediction_delta"],
        choices=sorted(OPTIONAL_FEATURE_GROUPS),
        help="Optional feature groups to add on top of the base TS-Hardness features.",
    )
    ap.add_argument("--output-score-file", required=True, type=Path)
    ap.add_argument("--output-report", required=True, type=Path)
    return ap.parse_args()


def _load_bundle(result_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False)
    true = np.load(result_dir / f"{split}_true.npy", allow_pickle=False)
    idx = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    if pred.shape != true.shape:
        raise ValueError(f"{result_dir}/{split}: pred/true mismatch {pred.shape} vs {true.shape}")
    if pred.shape[0] != idx.shape[0]:
        raise ValueError(f"{result_dir}/{split}: prediction rows and indices differ")
    return pred, true, idx


def _index_map(indices: np.ndarray) -> Dict[int, int]:
    return {int(v): i for i, v in enumerate(indices.tolist())}


def _feature_columns(feature_groups: Iterable[str]) -> List[str]:
    columns = list(BASE_FEATURE_COLUMNS)
    columns.extend(PREDICTION_DELTA_FEATURE_COLUMNS)
    for group in feature_groups:
        if group == "prediction_delta":
            continue
        columns.extend(OPTIONAL_FEATURE_GROUPS[group])
    return columns


def _features_from_scores(
    score_payload: np.lib.npyio.NpzFile,
    rows: np.ndarray,
    feature_columns: List[str],
) -> np.ndarray:
    neff = score_payload["ts_n_eff"][rows].astype(np.float32)
    values = {
        "ts_hardness": score_payload["ts_hardness"][rows].astype(np.float32),
        "ts_local_risk": score_payload["ts_local_risk"][rows].astype(np.float32),
        "ts_novelty": score_payload["ts_novelty"][rows].astype(np.float32),
        "ts_inv_neff": (1.0 / np.clip(neff, 1.0e-8, None)).astype(np.float32),
        "raw_local_risk": score_payload["raw_local_risk"][rows].astype(np.float32),
        "raw_novelty": score_payload["raw_novelty"][rows].astype(np.float32),
    }
    for optional_name in feature_columns:
        if optional_name in values:
            continue
        if optional_name in score_payload.files:
            values[optional_name] = score_payload[optional_name][rows].astype(np.float32)
        else:
            values[optional_name] = np.zeros(rows.shape[0], dtype=np.float32)
    return np.stack([values[name] for name in feature_columns], axis=1).astype(np.float32)


def _augment_design_matrix(x: np.ndarray) -> np.ndarray:
    """Add simple non-linear interactions for gain/error calibration models."""

    base = np.asarray(x, dtype=np.float32)
    if base.ndim != 2:
        raise ValueError("Design matrix must be 2-D.")
    cols = [base]
    # Indices follow FEATURE_COLUMNS.
    ts_hardness = base[:, 0]
    ts_local_risk = base[:, 1]
    raw_local_risk = base[:, 4]
    pred_delta_mae = base[:, 6]
    pred_delta_mse = base[:, 7]
    interactions = np.stack(
        [
            ts_local_risk * pred_delta_mae,
            raw_local_risk * pred_delta_mae,
            ts_hardness * pred_delta_mae,
            ts_local_risk * pred_delta_mse,
            pred_delta_mae / np.clip(ts_local_risk, 1.0e-6, None),
            pred_delta_mae / np.clip(raw_local_risk, 1.0e-6, None),
        ],
        axis=1,
    ).astype(np.float32)
    cols.append(interactions)
    return np.concatenate(cols, axis=1)


def _aligned_supervision(
    score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    split: str,
    metric: str,
    feature_columns: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.lib.npyio.NpzFile, np.ndarray]:
    scores = np.load(score_file, allow_pickle=False)
    score_idx = scores["query_indices"].astype(np.int64)
    b_pred, b_true, b_idx = _load_bundle(baseline_results, split)
    r_pred, r_true, r_idx = _load_bundle(retrieval_results, split)

    smap = _index_map(score_idx)
    bmap = _index_map(b_idx)
    rmap = _index_map(r_idx)
    common = sorted(set(smap) & set(bmap) & set(rmap))
    if not common:
        raise RuntimeError(f"No aligned samples for split={split}")

    s_rows = np.asarray([smap[i] for i in common], dtype=np.int64)
    b_rows = np.asarray([bmap[i] for i in common], dtype=np.int64)
    r_rows = np.asarray([rmap[i] for i in common], dtype=np.int64)

    x = _features_from_scores(scores, s_rows, feature_columns)
    baseline_error = compute_sample_errors(b_pred[b_rows], b_true[b_rows], metric=metric).astype(np.float32)
    retrieval_error = compute_sample_errors(r_pred[r_rows], r_true[r_rows], metric=metric).astype(np.float32)
    gain = (baseline_error - retrieval_error).astype(np.float32)
    return np.asarray(common, dtype=np.int64), x, baseline_error, gain, scores, s_rows


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo = float(np.min(x))
    hi = float(np.max(x))
    if np.isclose(lo, hi):
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _rank01(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32).reshape(-1)
    if values.size <= 1:
        return np.zeros_like(values, dtype=np.float32)
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(values.size, dtype=np.float32)
    return (ranks / float(values.size - 1)).astype(np.float32)


def _fit_models(x_cal: np.ndarray, error_cal: np.ndarray, gain_cal: np.ndarray):
    alphas = np.logspace(-4, 4, 17)
    x_aug = _augment_design_matrix(x_cal)
    error_model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    gain_model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    error_model.fit(x_aug, error_cal)
    gain_model.fit(x_aug, gain_cal)

    error_hgb = HistGradientBoostingRegressor(
        max_iter=40,
        learning_rate=0.08,
        max_leaf_nodes=7,
        l2_regularization=0.05,
        early_stopping=True,
        random_state=2026,
    )
    gain_hgb = HistGradientBoostingRegressor(
        max_iter=40,
        learning_rate=0.08,
        max_leaf_nodes=7,
        l2_regularization=0.05,
        early_stopping=True,
        random_state=2027,
    )
    error_hgb.fit(x_aug, error_cal)
    gain_hgb.fit(x_aug, gain_cal)

    positive = (gain_cal > 0).astype(np.int64)
    if np.unique(positive).shape[0] < 2:
        positive_model = None
    else:
        positive_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=2026),
        )
        positive_model.fit(x_aug, positive)

    top_error = np.zeros_like(positive)
    k_error = max(1, int(np.ceil(positive.shape[0] * 0.10)))
    top_error[np.argsort(error_cal)[::-1][:k_error]] = 1
    if np.unique(top_error).shape[0] < 2:
        top_error_model = None
    else:
        top_error_model = HistGradientBoostingClassifier(
            max_iter=40,
            learning_rate=0.08,
            max_leaf_nodes=7,
            l2_regularization=0.05,
            early_stopping=True,
            random_state=2029,
        )
        top_error_model.fit(x_aug, top_error)

    top_gain = np.zeros_like(positive)
    k_gain = max(1, int(np.ceil(positive.shape[0] * 0.10)))
    top_gain[np.argsort(gain_cal)[::-1][:k_gain]] = 1
    if np.unique(top_gain).shape[0] < 2:
        top_gain_model = None
    else:
        top_gain_model = HistGradientBoostingClassifier(
            max_iter=40,
            learning_rate=0.08,
            max_leaf_nodes=7,
            l2_regularization=0.05,
            early_stopping=True,
            random_state=2028,
        )
        top_gain_model.fit(x_aug, top_gain)

    return error_model, gain_model, positive_model, error_hgb, gain_hgb, top_gain_model, top_error_model


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    corr = spearmanr(a, b, nan_policy="omit").correlation
    return float(0.0 if corr is None or not np.isfinite(corr) else corr)


def _top_gain_summary(scores: np.ndarray, gain: np.ndarray, percents: Iterable[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    n = int(scores.shape[0])
    for p in percents:
        k = max(1, int(np.ceil(n * float(p) / 100.0)))
        rows = np.argsort(scores)[::-1][:k]
        out[f"top{p}_mean_gain"] = float(np.mean(gain[rows]))
    return out


def learn_and_export(
    dataset: str,
    calibration_score_file: Path,
    test_score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    calibration_split: str,
    test_split: str,
    metric: str,
    output_score_file: Path,
    feature_groups: Iterable[str] = ("prediction_delta",),
) -> Dict:
    selected_feature_groups = list(feature_groups)
    feature_columns = _feature_columns(selected_feature_groups)
    cal_idx, x_cal, error_cal, gain_cal, _, _ = _aligned_supervision(
        calibration_score_file,
        baseline_results,
        retrieval_results,
        calibration_split,
        metric,
        feature_columns,
    )
    test_idx, x_test, error_test, gain_test, test_scores, test_rows = _aligned_supervision(
        test_score_file,
        baseline_results,
        retrieval_results,
        test_split,
        metric,
        feature_columns,
    )

    (
        error_model,
        gain_model,
        positive_model,
        error_hgb,
        gain_hgb,
        top_gain_model,
        top_error_model,
    ) = _fit_models(x_cal, error_cal, gain_cal)
    x_test_aug = _augment_design_matrix(x_test)
    pred_error = error_model.predict(x_test_aug).astype(np.float32)
    pred_gain = gain_model.predict(x_test_aug).astype(np.float32)
    if positive_model is None:
        pred_positive = np.full_like(pred_gain, fill_value=float(np.mean(gain_cal > 0)))
    else:
        pred_positive = positive_model.predict_proba(x_test_aug)[:, 1].astype(np.float32)

    pred_error_hgb = error_hgb.predict(x_test_aug).astype(np.float32)
    pred_gain_hgb = gain_hgb.predict(x_test_aug).astype(np.float32)
    if top_gain_model is None:
        pred_top_gain_hgb = np.full_like(pred_gain, fill_value=0.10)
    else:
        pred_top_gain_hgb = top_gain_model.predict_proba(x_test_aug)[:, 1].astype(np.float32)
    if top_error_model is None:
        pred_top_error_hgb = np.full_like(pred_gain, fill_value=0.10)
    else:
        pred_top_error_hgb = top_error_model.predict_proba(x_test_aug)[:, 1].astype(np.float32)

    pred_blend = (_minmax(pred_error) + _minmax(pred_gain)) / 2.0
    pred_benefit_blend = (_minmax(pred_error) + _minmax(pred_gain) + _minmax(pred_positive)) / 3.0
    pred_error_gain_product = _minmax(pred_error) * _minmax(pred_gain)
    pred_hgb_blend = (_minmax(pred_error_hgb) + _minmax(pred_gain_hgb) + _minmax(pred_top_gain_hgb)) / 3.0
    pred_hgb_product = _minmax(pred_error_hgb) * _minmax(pred_gain_hgb)
    pred_oracle_like_blend = (
        _minmax(pred_top_error_hgb)
        + _minmax(pred_error_hgb)
        + _minmax(pred_gain_hgb)
    ) / 3.0
    payload = {key: test_scores[key][test_rows] for key in test_scores.files if key != "query_indices"}
    consensus_inputs = [
        payload["ts_local_risk"],
        payload["raw_local_risk"],
        payload.get("pred_delta_mae", np.zeros_like(pred_gain)),
        pred_error,
        pred_gain,
        pred_error_hgb,
        pred_gain_hgb,
    ]
    pred_rank_consensus = np.mean([_rank01(v) for v in consensus_inputs], axis=0).astype(np.float32)
    final_blend_inputs = [
        payload["raw_local_risk"],
        pred_gain,
        pred_error_gain_product,
        pred_top_gain_hgb,
    ]
    pred_final_blend = np.mean([_rank01(v) for v in final_blend_inputs], axis=0).astype(np.float32)
    payload.update(
        {
            "query_indices": test_idx.astype(np.int64),
            "learned_error_ridge": pred_error,
            "learned_gain_ridge": pred_gain,
            "learned_gain_positive": pred_positive,
            "learned_error_gain_blend": pred_blend.astype(np.float32),
            "learned_benefit_blend": pred_benefit_blend.astype(np.float32),
            "learned_error_gain_product": pred_error_gain_product.astype(np.float32),
            "learned_error_hgb": pred_error_hgb,
            "learned_gain_hgb": pred_gain_hgb,
            "learned_top_gain_hgb": pred_top_gain_hgb,
            "learned_top_error_hgb": pred_top_error_hgb,
            "learned_hgb_blend": pred_hgb_blend.astype(np.float32),
            "learned_hgb_product": pred_hgb_product.astype(np.float32),
            "learned_oracle_like_blend": pred_oracle_like_blend.astype(np.float32),
            "learned_rank_consensus": pred_rank_consensus,
            "learned_final_blend": pred_final_blend,
        }
    )
    output_score_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_score_file, **payload)

    selectors = {
        "ts_hardness": payload["ts_hardness"],
        "ts_local_risk": payload["ts_local_risk"],
        "raw_local_risk": payload["raw_local_risk"],
        "learned_error_ridge": pred_error,
        "learned_gain_ridge": pred_gain,
        "learned_gain_positive": pred_positive,
        "learned_error_gain_blend": pred_blend,
        "learned_benefit_blend": pred_benefit_blend,
        "learned_error_gain_product": pred_error_gain_product,
        "learned_error_hgb": pred_error_hgb,
        "learned_gain_hgb": pred_gain_hgb,
        "learned_top_gain_hgb": pred_top_gain_hgb,
        "learned_top_error_hgb": pred_top_error_hgb,
        "learned_hgb_blend": pred_hgb_blend,
        "learned_hgb_product": pred_hgb_product,
        "learned_oracle_like_blend": pred_oracle_like_blend,
        "learned_rank_consensus": pred_rank_consensus,
        "learned_final_blend": pred_final_blend,
        "oracle_true_error": error_test,
    }

    report = {
        "dataset": dataset,
        "calibration_score_file": str(calibration_score_file),
        "test_score_file": str(test_score_file),
        "output_score_file": str(output_score_file),
        "calibration": {
            "split": calibration_split,
            "num_samples": int(x_cal.shape[0]),
            "mean_error": float(np.mean(error_cal)),
            "mean_gain": float(np.mean(gain_cal)),
            "positive_gain_rate": float(np.mean(gain_cal > 0)),
        },
        "test": {
            "split": test_split,
            "num_samples": int(x_test.shape[0]),
            "mean_error": float(np.mean(error_test)),
            "mean_gain": float(np.mean(gain_test)),
            "positive_gain_rate": float(np.mean(gain_test > 0)),
        },
        "selector_quality": {},
        "feature_groups": selected_feature_groups,
        "feature_columns": feature_columns,
    }
    for name, values in selectors.items():
        metrics = {
            "spearman_error": _safe_spearman(values, error_test),
            "spearman_gain": _safe_spearman(values, gain_test),
            **_top_gain_summary(values, gain_test, [10, 20, 30, 50]),
        }
        if np.unique(gain_test > 0).shape[0] == 2:
            labels = (gain_test > 0).astype(np.int64)
            try:
                metrics["positive_gain_auroc"] = float(roc_auc_score(labels, values))
                metrics["positive_gain_auprc"] = float(average_precision_score(labels, values))
            except ValueError:
                metrics["positive_gain_auroc"] = 0.0
                metrics["positive_gain_auprc"] = 0.0
        report["selector_quality"][name] = metrics
    return report


def main() -> None:
    args = parse_args()
    report = learn_and_export(
        dataset=args.dataset,
        calibration_score_file=args.calibration_score_file.expanduser().resolve(),
        test_score_file=args.test_score_file.expanduser().resolve(),
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        calibration_split=args.calibration_split,
        test_split=args.test_split,
        metric=args.metric,
        output_score_file=args.output_score_file.expanduser().resolve(),
        feature_groups=args.feature_groups,
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_report)


if __name__ == "__main__":
    main()
