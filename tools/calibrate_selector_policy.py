#!/usr/bin/env python3
"""Choose hard-sample selectors by validation-set retrieval-gain calibration."""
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

from tools.compare_retrieval_gain_by_hardness import analyze


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Select the best hardness selector on a calibration split.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--calibration-score-file", required=True, type=Path)
    ap.add_argument("--test-score-file", required=True, type=Path)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--calibration-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument("--percents", nargs="+", type=int, default=[10, 20, 30, 50])
    ap.add_argument(
        "--candidate-selectors",
        nargs="+",
        default=[
            "ts_hardness",
            "ts_local_risk",
            "raw_local_risk",
            "learned_error_ridge",
            "learned_gain_ridge",
            "learned_gain_positive",
            "learned_error_gain_blend",
            "learned_benefit_blend",
            "pred_delta_mae",
            "learned_error_hgb",
            "learned_gain_hgb",
            "learned_top_gain_hgb",
            "learned_top_error_hgb",
            "learned_hgb_blend",
            "learned_oracle_like_blend",
        ],
    )
    ap.add_argument("--output-score-file", required=True, type=Path)
    ap.add_argument("--output-report", required=True, type=Path)
    return ap.parse_args()


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    return {key: payload[key] for key in payload.files}


def _choose_by_calibration_gap(cal_report: Dict, candidates: Iterable[str], percents: Iterable[int]) -> Dict[int, Dict]:
    oracle_by_percent = {
        int(row["top_percent"]): row
        for row in cal_report["selectors"]["oracle_true_error"]
    }
    chosen: Dict[int, Dict] = {}
    for pct in percents:
        oracle_row = oracle_by_percent[int(pct)]
        rows = []
        for selector in candidates:
            if selector not in cal_report["selectors"]:
                continue
            row_by_percent = {int(row["top_percent"]): row for row in cal_report["selectors"][selector]}
            row = row_by_percent[int(pct)]
            mae_gap = abs(float(row["mae_improvement_pct"]) - float(oracle_row["mae_improvement_pct"]))
            mse_gap = abs(float(row["mse_improvement_pct"]) - float(oracle_row["mse_improvement_pct"]))
            # MAE is the primary reporting target; MSE breaks ties.
            rows.append((mae_gap, mse_gap, selector, row))
        if not rows:
            raise RuntimeError("No candidate selectors were available in calibration report.")
        rows.sort(key=lambda x: (x[0], x[1], x[2]))
        chosen[int(pct)] = {
            "selector": rows[0][2],
            "calibration_mae_gap": float(rows[0][0]),
            "calibration_mse_gap": float(rows[0][1]),
            "calibration_row": rows[0][3],
            "calibration_oracle_row": oracle_row,
        }
    return chosen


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
    candidate_selectors: Iterable[str],
    output_score_file: Path,
) -> Dict:
    candidates = list(candidate_selectors)
    selectors_for_analysis = candidates + ["oracle_true_error"]
    cal_report = analyze(
        dataset=dataset,
        baseline_results=baseline_results,
        retrieval_results=retrieval_results,
        hardness_score_file=calibration_score_file,
        split=calibration_split,
        metric=metric,
        percents=percents,
        selectors=selectors_for_analysis,
    )
    chosen = _choose_by_calibration_gap(cal_report, candidates, percents)

    test_payload = _load_npz(test_score_file)
    out_payload = dict(test_payload)
    for pct, info in chosen.items():
        selector = info["selector"]
        if selector not in test_payload:
            raise KeyError(f"Chosen selector '{selector}' is missing from test score file.")
        out_payload[f"calibrated_gap_top{pct}"] = test_payload[selector].astype(np.float32, copy=False)

    output_score_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_score_file, **out_payload)

    return {
        "dataset": dataset,
        "calibration_score_file": str(calibration_score_file),
        "test_score_file": str(test_score_file),
        "output_score_file": str(output_score_file),
        "calibration_split": calibration_split,
        "test_split": test_split,
        "metric": metric,
        "chosen_by_percent": chosen,
    }


def main() -> None:
    args = parse_args()
    report = calibrate_and_export(
        dataset=args.dataset,
        calibration_score_file=args.calibration_score_file.expanduser().resolve(),
        test_score_file=args.test_score_file.expanduser().resolve(),
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        calibration_split=args.calibration_split,
        test_split=args.test_split,
        metric=args.metric,
        percents=args.percents,
        candidate_selectors=args.candidate_selectors,
        output_score_file=args.output_score_file.expanduser().resolve(),
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_report)


if __name__ == "__main__":
    main()
