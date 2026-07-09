#!/usr/bin/env python3
"""Compare retrieval gains on hard samples selected by different hardness scores."""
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

from tools.error_metrics_utils import compute_sample_errors


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compare baseline vs retrieval improvements on TS-Hardness and oracle hard buckets."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--hardness-score-file", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument("--percents", nargs="+", type=int, default=[10, 20, 30])
    ap.add_argument("--selectors", nargs="+", default=["ts_hardness", "ts_local_risk", "raw_local_risk", "oracle_true_error"])
    ap.add_argument("--output", required=True, type=Path)
    return ap.parse_args()


def _load_bundle(result_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False)
    true = np.load(result_dir / f"{split}_true.npy", allow_pickle=False)
    idx = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    if pred.shape != true.shape:
        raise ValueError(f"{result_dir}: pred/true shape mismatch {pred.shape} vs {true.shape}")
    if pred.shape[0] != idx.shape[0]:
        raise ValueError(f"{result_dir}: rows and indices mismatch")
    return pred, true, idx


def _index_map(indices: np.ndarray) -> Dict[int, int]:
    return {int(v): pos for pos, v in enumerate(indices.tolist())}


def _aligned_arrays(
    baseline_results: Path,
    retrieval_results: Path,
    score_file: Path,
    split: str,
    metric: str,
) -> Dict[str, np.ndarray]:
    b_pred, b_true, b_idx = _load_bundle(baseline_results, split)
    r_pred, r_true, r_idx = _load_bundle(retrieval_results, split)
    scores = np.load(score_file, allow_pickle=False)
    score_idx = scores["query_indices"].astype(np.int64)

    b_map = _index_map(b_idx)
    r_map = _index_map(r_idx)
    s_map = _index_map(score_idx)
    common = sorted(set(b_map) & set(r_map) & set(s_map))
    if not common:
        raise RuntimeError("No aligned samples across baseline, retrieval, and hardness scores.")

    b_rows = np.asarray([b_map[i] for i in common], dtype=np.int64)
    r_rows = np.asarray([r_map[i] for i in common], dtype=np.int64)
    s_rows = np.asarray([s_map[i] for i in common], dtype=np.int64)

    b_err_mae = compute_sample_errors(b_pred[b_rows], b_true[b_rows], metric="mae")
    r_err_mae = compute_sample_errors(r_pred[r_rows], r_true[r_rows], metric="mae")
    b_err_mse = compute_sample_errors(b_pred[b_rows], b_true[b_rows], metric="mse")
    r_err_mse = compute_sample_errors(r_pred[r_rows], r_true[r_rows], metric="mse")
    selector_true_error = compute_sample_errors(b_pred[b_rows], b_true[b_rows], metric=metric)

    out: Dict[str, np.ndarray] = {
        "indices": np.asarray(common, dtype=np.int64),
        "baseline_mae": b_err_mae.astype(np.float32),
        "retrieval_mae": r_err_mae.astype(np.float32),
        "baseline_mse": b_err_mse.astype(np.float32),
        "retrieval_mse": r_err_mse.astype(np.float32),
        "oracle_true_error": selector_true_error.astype(np.float32),
    }
    oracle_gain = (b_err_mae - r_err_mae).astype(np.float32)
    out["oracle_gain"] = oracle_gain
    out["oracle_error_gain"] = (b_err_mae * np.maximum(oracle_gain, 0.0)).astype(np.float32)
    for key in scores.files:
        if key == "query_indices":
            continue
        arr = scores[key]
        if arr.ndim == 1 and arr.shape[0] == score_idx.shape[0]:
            out[key] = arr[s_rows].astype(np.float32, copy=False)
    return out


def _top_indices(scores: np.ndarray, percent: int) -> np.ndarray:
    n = int(scores.shape[0])
    k = max(1, int(np.ceil(n * float(percent) / 100.0)))
    return np.argsort(scores)[::-1][:k].astype(np.int64)


def _improvement_pct(base: float, retr: float) -> float:
    return float((base - retr) / max(abs(base), 1.0e-12) * 100.0)


def _bucket_metrics(data: Dict[str, np.ndarray], rows: np.ndarray) -> Dict[str, float]:
    b_mae = float(np.mean(data["baseline_mae"][rows]))
    r_mae = float(np.mean(data["retrieval_mae"][rows]))
    b_mse = float(np.mean(data["baseline_mse"][rows]))
    r_mse = float(np.mean(data["retrieval_mse"][rows]))
    return {
        "num_samples": int(rows.shape[0]),
        "baseline_mae": b_mae,
        "retrieval_mae": r_mae,
        "mae_improvement_pct": _improvement_pct(b_mae, r_mae),
        "baseline_mse": b_mse,
        "retrieval_mse": r_mse,
        "mse_improvement_pct": _improvement_pct(b_mse, r_mse),
    }


def analyze(
    dataset: str,
    baseline_results: Path,
    retrieval_results: Path,
    hardness_score_file: Path,
    split: str,
    metric: str,
    percents: Iterable[int],
    selectors: Iterable[str],
) -> Dict:
    data = _aligned_arrays(baseline_results, retrieval_results, hardness_score_file, split, metric)
    overall_rows = np.arange(data["indices"].shape[0], dtype=np.int64)
    out = {
        "dataset": dataset,
        "split": split,
        "metric_for_selection": metric,
        "baseline_results": str(baseline_results),
        "retrieval_results": str(retrieval_results),
        "hardness_score_file": str(hardness_score_file),
        "total_aligned_samples": int(overall_rows.shape[0]),
        "overall": _bucket_metrics(data, overall_rows),
        "selectors": {},
    }

    selector_names = list(selectors)
    missing = [name for name in selector_names if name not in data]
    if missing:
        raise KeyError(f"Missing selectors in score file/aligned data: {missing}")

    for p in percents:
        oracle_rows = _top_indices(data["oracle_true_error"], int(p))
        oracle_set = set(oracle_rows.tolist())
        for selector in selector_names:
            rows = _top_indices(data[selector], int(p))
            row_set = set(rows.tolist())
            inter = len(row_set & oracle_set)
            union = len(row_set | oracle_set)
            entry = _bucket_metrics(data, rows)
            entry.update(
                {
                    "top_percent": int(p),
                    "oracle_overlap": int(inter),
                    "oracle_recall_at_same_k": float(inter / max(len(oracle_set), 1)),
                    "oracle_jaccard": float(inter / max(union, 1)),
                    "selector_threshold_min": float(np.min(data[selector][rows])),
                }
            )
            out["selectors"].setdefault(selector, []).append(entry)
    return out


def main() -> None:
    args = parse_args()
    result = analyze(
        dataset=args.dataset,
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        hardness_score_file=args.hardness_score_file.expanduser().resolve(),
        split=args.split,
        metric=args.metric,
        percents=args.percents,
        selectors=args.selectors,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
