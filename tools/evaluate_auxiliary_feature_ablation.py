#!/usr/bin/env python3
"""Fast ablation for auxiliary hard-sample selector features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.compare_retrieval_gain_by_hardness import _aligned_arrays, _top_indices
from tools.learn_hardness_selectors import (
    BASE_FEATURE_COLUMNS,
    OPTIONAL_FEATURE_GROUPS,
    PREDICTION_DELTA_FEATURE_COLUMNS,
)


FINAL_ABLATIONS = {
    "structural_only": [],
    "plus_prediction_delta": ["prediction_delta"],
    "plus_timestamp": ["prediction_delta", "timestamp"],
    "plus_position": ["prediction_delta", "position"],
    "plus_regime": ["prediction_delta", "regime"],
    "final_no_regime": ["prediction_delta", "timestamp", "position"],
    "final_full": ["prediction_delta", "timestamp", "position", "regime"],
    "benefit_neighbors": ["prediction_delta", "retrieval_benefit"],
    "benefit_full": ["prediction_delta", "timestamp", "position", "regime", "retrieval_benefit"],
}


EXPLORATORY_ABLATIONS = {
    "pred_delta": ["prediction_delta"],
    "plus_timestamp": ["prediction_delta", "timestamp"],
    "plus_position": ["prediction_delta", "position"],
    "plus_regime": ["prediction_delta", "regime"],
    "plus_channel": ["prediction_delta", "channel"],
    "plus_neighbor": ["prediction_delta", "neighbor"],
    "time_all": ["prediction_delta", "timestamp", "position"],
    "dynamics_all": ["prediction_delta", "regime", "channel"],
    "deployable_all": ["prediction_delta", "timestamp", "position", "regime", "channel"],
    "all_with_neighbor": ["prediction_delta", "timestamp", "position", "regime", "channel", "neighbor"],
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate auxiliary feature groups for retrieval-gain hard buckets.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--calibration-score-file", required=True, type=Path)
    ap.add_argument("--test-score-file", required=True, type=Path)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--calibration-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument("--variant-set", default="final", choices=["final", "exploratory"])
    ap.add_argument("--output", required=True, type=Path)
    return ap.parse_args()


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    corr = spearmanr(a, b, nan_policy="omit").correlation
    return float(0.0 if corr is None or not np.isfinite(corr) else corr)


def _load_supervision(
    score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    split: str,
    metric: str,
) -> Dict[str, np.ndarray]:
    data = _aligned_arrays(baseline_results, retrieval_results, score_file, split, metric)
    data["gain_mae"] = (data["baseline_mae"] - data["retrieval_mae"]).astype(np.float32)
    return data


def _features(data: Dict[str, np.ndarray], columns: List[str]) -> np.ndarray:
    values = []
    for col in columns:
        if col == "ts_inv_neff":
            arr = 1.0 / np.clip(data["ts_n_eff"], 1.0e-8, None)
        else:
            arr = data.get(col)
            if arr is None:
                arr = np.zeros_like(data["oracle_true_error"], dtype=np.float32)
        values.append(np.asarray(arr, dtype=np.float32))
    return np.stack(values, axis=1).astype(np.float32)


def _columns_for_groups(groups: Iterable[str]) -> List[str]:
    columns = list(BASE_FEATURE_COLUMNS)
    for group in groups:
        if group == "prediction_delta":
            columns.extend(PREDICTION_DELTA_FEATURE_COLUMNS)
        else:
            columns.extend(OPTIONAL_FEATURE_GROUPS[group])
    return columns


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.shape[0] <= 1:
        return np.zeros_like(x)
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(x.shape[0], dtype=np.float32)
    return ranks / float(x.shape[0] - 1)


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.min(x)), float(np.max(x))
    if np.isclose(lo, hi):
        return np.zeros_like(x)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _augment_for_ablation(x: np.ndarray) -> np.ndarray:
    base = np.asarray(x, dtype=np.float32)
    ts_hardness = base[:, 0]
    ts_local_risk = base[:, 1]
    raw_local_risk = base[:, 4]
    if base.shape[1] >= len(BASE_FEATURE_COLUMNS) + len(PREDICTION_DELTA_FEATURE_COLUMNS):
        pred_delta_mae = base[:, 6]
        pred_delta_mse = base[:, 7]
    else:
        pred_delta_mae = np.zeros(base.shape[0], dtype=np.float32)
        pred_delta_mse = np.zeros(base.shape[0], dtype=np.float32)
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
    return np.concatenate([base, interactions], axis=1)


def _fit_fast_selectors(
    x_cal: np.ndarray,
    error_cal: np.ndarray,
    gain_cal: np.ndarray,
    x_test: np.ndarray,
    raw_local_risk: np.ndarray,
) -> Dict[str, np.ndarray]:
    alphas = np.logspace(-4, 4, 17)
    x_cal_aug = _augment_for_ablation(x_cal)
    x_test_aug = _augment_for_ablation(x_test)
    error_model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    gain_model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    error_model.fit(x_cal_aug, error_cal)
    gain_model.fit(x_cal_aug, gain_cal)
    pred_error = error_model.predict(x_test_aug).astype(np.float32)
    pred_gain = gain_model.predict(x_test_aug).astype(np.float32)

    positive = (gain_cal > 0).astype(np.int64)
    if np.unique(positive).shape[0] < 2:
        pred_positive = np.full_like(pred_gain, float(np.mean(positive)))
    else:
        positive_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=2026),
        )
        positive_model.fit(x_cal_aug, positive)
        pred_positive = positive_model.predict_proba(x_test_aug)[:, 1].astype(np.float32)

    product = _minmax(pred_error) * _minmax(pred_gain)
    return {
        "fast_error_ridge": pred_error,
        "fast_gain_ridge": pred_gain,
        "fast_positive_gain": pred_positive,
        "fast_benefit_blend": (_minmax(pred_error) + _minmax(pred_gain) + _minmax(pred_positive)) / 3.0,
        "fast_error_gain_product": product.astype(np.float32),
        "fast_final_blend": np.mean([_rank01(raw_local_risk), _rank01(pred_gain), _rank01(product)], axis=0).astype(np.float32),
    }


def _improvement_pct(base: np.ndarray, retr: np.ndarray, rows: np.ndarray) -> float:
    b = float(np.mean(base[rows]))
    r = float(np.mean(retr[rows]))
    return float((b - r) / max(abs(b), 1.0e-12) * 100.0)


def _selector_table(
    selectors: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    percents: Iterable[int],
) -> Dict[str, List[Dict[str, float]]]:
    out: Dict[str, List[Dict[str, float]]] = {}
    oracle_rows_by_p = {p: _top_indices(test["oracle_true_error"], p) for p in percents}
    oracle_imp_by_p = {
        p: _improvement_pct(test["baseline_mae"], test["retrieval_mae"], rows)
        for p, rows in oracle_rows_by_p.items()
    }
    for name, score in selectors.items():
        entries = []
        for p in percents:
            rows = _top_indices(score, p)
            oracle_rows = oracle_rows_by_p[p]
            overlap = len(set(rows.tolist()) & set(oracle_rows.tolist())) / max(len(oracle_rows), 1)
            imp = _improvement_pct(test["baseline_mae"], test["retrieval_mae"], rows)
            entries.append(
                {
                    "top_percent": int(p),
                    "mae_improvement_pct": imp,
                    "oracle_mae_improvement_pct": oracle_imp_by_p[p],
                    "abs_gap_to_oracle": abs(imp - oracle_imp_by_p[p]),
                    "oracle_recall_at_same_k": float(overlap),
                }
            )
        out[name] = entries
    return out


def evaluate(
    dataset: str,
    calibration_score_file: Path,
    test_score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    calibration_split: str,
    test_split: str,
    metric: str,
    variant_set: str = "final",
) -> Dict:
    cal = _load_supervision(calibration_score_file, baseline_results, retrieval_results, calibration_split, metric)
    test = _load_supervision(test_score_file, baseline_results, retrieval_results, test_split, metric)
    ablations = FINAL_ABLATIONS if variant_set == "final" else EXPLORATORY_ABLATIONS
    report = {
        "dataset": dataset,
        "variant_set": variant_set,
        "calibration_score_file": str(calibration_score_file),
        "test_score_file": str(test_score_file),
        "num_calibration": int(cal["indices"].shape[0]),
        "num_test": int(test["indices"].shape[0]),
        "feature_diagnostics": {},
        "ablations": {},
    }

    for group_name, cols in OPTIONAL_FEATURE_GROUPS.items():
        diagnostics = {}
        for col in cols:
            if col not in test:
                continue
            diagnostics[col] = {
                "spearman_error": _safe_spearman(test[col], test["oracle_true_error"]),
                "spearman_gain": _safe_spearman(test[col], test["gain_mae"]),
            }
        report["feature_diagnostics"][group_name] = diagnostics

    fixed_selectors = {
        "ts_hardness": test["ts_hardness"],
        "ts_local_risk": test["ts_local_risk"],
        "raw_local_risk": test["raw_local_risk"],
        "oracle_true_error": test["oracle_true_error"],
    }
    for name, groups in ablations.items():
        columns = _columns_for_groups(groups)
        x_cal = _features(cal, columns)
        x_test = _features(test, columns)
        learned = _fit_fast_selectors(
            x_cal=x_cal,
            error_cal=cal["oracle_true_error"],
            gain_cal=cal["gain_mae"],
            x_test=x_test,
            raw_local_risk=test["raw_local_risk"],
        )
        selectors = {**fixed_selectors, **learned}
        table = _selector_table(selectors, test, [10, 20, 30, 50])
        best_by_top = {}
        for p in [10, 20, 30, 50]:
            candidates = []
            for selector, entries in table.items():
                if selector == "oracle_true_error":
                    continue
                entry = next(e for e in entries if e["top_percent"] == p)
                candidates.append((entry["abs_gap_to_oracle"], selector, entry))
            candidates.sort(key=lambda x: x[0])
            best_by_top[str(p)] = {"selector": candidates[0][1], **candidates[0][2]}
        report["ablations"][name] = {
            "feature_groups": groups,
            "feature_columns": columns,
            "selectors": table,
            "best_by_top": best_by_top,
        }
    return report


def main() -> None:
    args = parse_args()
    report = evaluate(
        dataset=args.dataset,
        calibration_score_file=args.calibration_score_file.expanduser().resolve(),
        test_score_file=args.test_score_file.expanduser().resolve(),
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        calibration_split=args.calibration_split,
        test_split=args.test_split,
        metric=args.metric,
        variant_set=args.variant_set,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
