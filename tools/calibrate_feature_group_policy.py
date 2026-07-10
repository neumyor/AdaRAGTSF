#!/usr/bin/env python3
"""Validation-only policy selection for retrieval-beneficial hard buckets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.compare_retrieval_gain_by_hardness import _aligned_arrays, _top_indices
from tools.evaluate_auxiliary_feature_ablation import (
    FINAL_ABLATIONS,
    _columns_for_groups,
    _features,
    _fit_fast_selectors,
    _improvement_pct,
)


ORACLE_TARGETS = ("true_error", "gain", "error_gain")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Select feature group and selector using calibration data only.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--calibration-score-file", required=True, type=Path)
    ap.add_argument(
        "--policy-train-score-file",
        type=Path,
        default=None,
        help="Optional train score file used to train candidate selectors.",
    )
    ap.add_argument(
        "--policy-select-score-file",
        type=Path,
        default=None,
        help="Optional validation score file used only to select the feature group and selector.",
    )
    ap.add_argument("--test-score-file", required=True, type=Path)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--calibration-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument("--percents", nargs="+", type=int, default=[10, 20, 30, 50])
    ap.add_argument("--oracle-targets", nargs="+", default=list(ORACLE_TARGETS), choices=list(ORACLE_TARGETS))
    ap.add_argument("--selection-fraction", type=float, default=0.5)
    ap.add_argument("--output-score-file", required=True, type=Path)
    ap.add_argument("--output-report", required=True, type=Path)
    return ap.parse_args()


def _load_data(score_file: Path, baseline_results: Path, retrieval_results: Path, split: str, metric: str) -> Dict[str, np.ndarray]:
    data = _aligned_arrays(baseline_results, retrieval_results, score_file, split, metric)
    gain = (data["baseline_mae"] - data["retrieval_mae"]).astype(np.float32)
    data["gain_mae"] = gain
    data["oracle_gain"] = gain
    data["oracle_error_gain"] = (data["baseline_mae"] * np.maximum(gain, 0.0)).astype(np.float32)
    return data


def _concat_data(items: Iterable[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    data_list = list(items)
    if not data_list:
        raise ValueError("At least one data dictionary is required.")
    keys = set(data_list[0])
    for data in data_list[1:]:
        keys &= set(data)
    out: Dict[str, np.ndarray] = {}
    for key in sorted(keys):
        values = [data[key] for data in data_list if isinstance(data.get(key), np.ndarray)]
        if len(values) == len(data_list) and values[0].ndim >= 1:
            out[key] = np.concatenate(values, axis=0)
    return out


def _chronological_train_select_split(n: int, selection_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    if n < 4:
        raise ValueError("Need at least four calibration samples for train/select split.")
    frac = float(np.clip(selection_fraction, 0.2, 0.8))
    n_select = max(1, int(np.ceil(n * frac)))
    cut = max(1, n - n_select)
    if cut >= n:
        cut = n - 1
    train_rows = np.arange(0, cut, dtype=np.int64)
    select_rows = np.arange(cut, n, dtype=np.int64)
    return train_rows, select_rows


def _oracle_score(data: Dict[str, np.ndarray], target: str) -> np.ndarray:
    if target == "true_error":
        return data["oracle_true_error"]
    if target == "gain":
        return data["oracle_gain"]
    if target == "error_gain":
        return data["oracle_error_gain"]
    raise KeyError(target)


def _bucket_gain(data: Dict[str, np.ndarray], rows: np.ndarray) -> float:
    return _improvement_pct(data["baseline_mae"], data["retrieval_mae"], rows)


def _candidate_gap(
    data: Dict[str, np.ndarray],
    score: np.ndarray,
    oracle_target: str,
    percent: int,
) -> Dict[str, float]:
    selector_rows = _top_indices(score, percent)
    oracle_rows = _top_indices(_oracle_score(data, oracle_target), percent)
    selector_gain = _bucket_gain(data, selector_rows)
    oracle_gain = _bucket_gain(data, oracle_rows)
    recall = len(set(selector_rows.tolist()) & set(oracle_rows.tolist())) / max(len(oracle_rows), 1)
    return {
        "mae_improvement_pct": selector_gain,
        "oracle_mae_improvement_pct": oracle_gain,
        "abs_gap_to_oracle": abs(selector_gain - oracle_gain),
        "oracle_recall_at_same_k": float(recall),
    }


def _fit_variant_selectors(
    train_data: Dict[str, np.ndarray],
    target_data: Dict[str, np.ndarray],
    train_rows: np.ndarray,
    target_rows: np.ndarray,
    groups: Iterable[str],
) -> Dict[str, np.ndarray]:
    columns = _columns_for_groups(groups)
    x_train = _features(train_data, columns)[train_rows]
    x_target = _features(target_data, columns)[target_rows]
    learned = _fit_fast_selectors(
        x_cal=x_train,
        error_cal=train_data["oracle_true_error"][train_rows],
        gain_cal=train_data["gain_mae"][train_rows],
        x_test=x_target,
        raw_local_risk=target_data["raw_local_risk"][target_rows],
    )
    fixed = {
        "ts_hardness": target_data["ts_hardness"][target_rows],
        "ts_local_risk": target_data["ts_local_risk"][target_rows],
        "raw_local_risk": target_data["raw_local_risk"][target_rows],
    }
    return {**fixed, **learned}


def select_policy(
    calibration_data: Dict[str, np.ndarray],
    percents: Iterable[int],
    oracle_targets: Iterable[str],
    selection_fraction: float,
) -> Dict[str, Dict[str, Dict]]:
    n = int(calibration_data["indices"].shape[0])
    train_rows, select_rows = _chronological_train_select_split(n, selection_fraction)
    select_data = {key: value[select_rows] for key, value in calibration_data.items() if isinstance(value, np.ndarray)}
    choices: Dict[str, Dict[str, Dict]] = {}
    for target in oracle_targets:
        choices[target] = {}
        for pct in percents:
            candidates = []
            for variant, groups in FINAL_ABLATIONS.items():
                scores_by_selector = _fit_variant_selectors(
                    train_data=calibration_data,
                    target_data=calibration_data,
                    train_rows=train_rows,
                    target_rows=select_rows,
                    groups=groups,
                )
                for selector, score in scores_by_selector.items():
                    metrics = _candidate_gap(select_data, score, target, int(pct))
                    candidates.append((metrics["abs_gap_to_oracle"], variant, selector, metrics))
            candidates.sort(key=lambda x: (x[0], x[1], x[2]))
            choices[target][str(int(pct))] = {
                "variant": candidates[0][1],
                "feature_groups": list(FINAL_ABLATIONS[candidates[0][1]]),
                "selector": candidates[0][2],
                "selection_metrics": candidates[0][3],
            }
    return choices


def select_policy_from_train_select(
    train_data: Dict[str, np.ndarray],
    select_data: Dict[str, np.ndarray],
    percents: Iterable[int],
    oracle_targets: Iterable[str],
) -> Dict[str, Dict[str, Dict]]:
    train_rows = np.arange(train_data["indices"].shape[0], dtype=np.int64)
    select_rows = np.arange(select_data["indices"].shape[0], dtype=np.int64)
    choices: Dict[str, Dict[str, Dict]] = {}
    for target in oracle_targets:
        choices[target] = {}
        for pct in percents:
            candidates = []
            for variant, groups in FINAL_ABLATIONS.items():
                scores_by_selector = _fit_variant_selectors(
                    train_data=train_data,
                    target_data=select_data,
                    train_rows=train_rows,
                    target_rows=select_rows,
                    groups=groups,
                )
                for selector, score in scores_by_selector.items():
                    metrics = _candidate_gap(select_data, score, target, int(pct))
                    candidates.append((metrics["abs_gap_to_oracle"], variant, selector, metrics))
            candidates.sort(key=lambda x: (x[0], x[1], x[2]))
            choices[target][str(int(pct))] = {
                "variant": candidates[0][1],
                "feature_groups": list(FINAL_ABLATIONS[candidates[0][1]]),
                "selector": candidates[0][2],
                "selection_metrics": candidates[0][3],
            }
    return choices


def _predict_selected_on_test(
    calibration_data: Dict[str, np.ndarray],
    test_data: Dict[str, np.ndarray],
    choices: Dict[str, Dict[str, Dict]],
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    all_train_rows = np.arange(calibration_data["indices"].shape[0], dtype=np.int64)
    all_test_rows = np.arange(test_data["indices"].shape[0], dtype=np.int64)
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    for target, by_percent in choices.items():
        for pct, choice in by_percent.items():
            variant = choice["variant"]
            selector = choice["selector"]
            if variant not in cache:
                cache[variant] = _fit_variant_selectors(
                    train_data=calibration_data,
                    target_data=test_data,
                    train_rows=all_train_rows,
                    target_rows=all_test_rows,
                    groups=FINAL_ABLATIONS[variant],
                )
            out[f"policy_{target}_top{pct}"] = cache[variant][selector].astype(np.float32, copy=False)
    return out


def _evaluate_policy_on_test(
    test_data: Dict[str, np.ndarray],
    policy_scores: Dict[str, np.ndarray],
    choices: Dict[str, Dict[str, Dict]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    report: Dict[str, Dict[str, Dict[str, float]]] = {}
    for target, by_percent in choices.items():
        report[target] = {}
        for pct in by_percent:
            score_name = f"policy_{target}_top{pct}"
            report[target][pct] = _candidate_gap(test_data, policy_scores[score_name], target, int(pct))
    return report


def calibrate_and_export(
    dataset: str,
    calibration_score_file: Path,
    test_score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    calibration_split: str,
    test_split: str,
    metric: str,
    percents: Iterable[int],
    oracle_targets: Iterable[str],
    selection_fraction: float,
    output_score_file: Path,
    policy_train_score_file: Path | None = None,
    policy_select_score_file: Path | None = None,
) -> Dict:
    if policy_train_score_file is not None or policy_select_score_file is not None:
        if policy_train_score_file is None or policy_select_score_file is None:
            raise ValueError("policy_train_score_file and policy_select_score_file must be provided together.")
        train = _load_data(policy_train_score_file, baseline_results, retrieval_results, "train", metric)
        select = _load_data(policy_select_score_file, baseline_results, retrieval_results, calibration_split, metric)
        final_train = _concat_data([train, select])
        choices = select_policy_from_train_select(train, select, percents, oracle_targets)
        mode = "train_select"
    else:
        cal = _load_data(calibration_score_file, baseline_results, retrieval_results, calibration_split, metric)
        final_train = cal
        choices = select_policy(cal, percents, oracle_targets, selection_fraction)
        mode = "split_calibration"
    test = _load_data(test_score_file, baseline_results, retrieval_results, test_split, metric)
    policy_scores = _predict_selected_on_test(final_train, test, choices)
    test_eval = _evaluate_policy_on_test(test, policy_scores, choices)

    test_payload = np.load(test_score_file, allow_pickle=False)
    payload = {key: test_payload[key] for key in test_payload.files}
    payload.update(policy_scores)
    output_score_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_score_file, **payload)
    return {
        "dataset": dataset,
        "calibration_score_file": str(calibration_score_file),
        "test_score_file": str(test_score_file),
        "output_score_file": str(output_score_file),
        "calibration_split": calibration_split,
        "test_split": test_split,
        "metric": metric,
        "policy_mode": mode,
        "selection_fraction": float(selection_fraction),
        "num_calibration": int(final_train["indices"].shape[0]),
        "num_test": int(test["indices"].shape[0]),
        "choices": choices,
        "test_evaluation": test_eval,
    }


def main() -> None:
    args = parse_args()
    report = calibrate_and_export(
        dataset=args.dataset,
        calibration_score_file=args.calibration_score_file.expanduser().resolve(),
        policy_train_score_file=args.policy_train_score_file.expanduser().resolve() if args.policy_train_score_file else None,
        policy_select_score_file=args.policy_select_score_file.expanduser().resolve() if args.policy_select_score_file else None,
        test_score_file=args.test_score_file.expanduser().resolve(),
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        calibration_split=args.calibration_split,
        test_split=args.test_split,
        metric=args.metric,
        percents=args.percents,
        oracle_targets=args.oracle_targets,
        selection_fraction=args.selection_fraction,
        output_score_file=args.output_score_file.expanduser().resolve(),
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_report)


if __name__ == "__main__":
    main()
