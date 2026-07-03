#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np


def load_split_bundle(result_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False)
    true = np.load(result_dir / f"{split}_true.npy", allow_pickle=False)
    idx = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    return pred, true, idx


def load_difficulty(path: Path) -> Dict[int, float]:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return {int(i): float(v) for i, v in zip(arr[:, 0], arr[:, 1])}
    if arr.ndim == 1:
        return {int(i): float(v) for i, v in enumerate(arr.tolist())}
    raise ValueError(f"Unsupported difficulty shape: {arr.shape}")


def sample_mae(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(pred - true), axis=(1, 2))


def sample_mse(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.mean((pred - true) ** 2, axis=(1, 2))


def analyze(
    dataset: str,
    baseline_results: Path,
    retrieval_results: Path,
    difficulty_file: Path,
    percents: List[int],
) -> Dict[str, Any]:
    b_pred, b_true, b_idx = load_split_bundle(baseline_results, "test")
    r_pred, r_true, r_idx = load_split_bundle(retrieval_results, "test")
    diff = load_difficulty(difficulty_file)

    b_map = {int(v): i for i, v in enumerate(b_idx.tolist())}
    r_map = {int(v): i for i, v in enumerate(r_idx.tolist())}
    common = sorted(set(b_map) & set(r_map) & set(diff))
    if not common:
        raise RuntimeError("No aligned samples among baseline/retrieval/difficulty")

    b_mae_all = sample_mae(b_pred, b_true)
    b_mse_all = sample_mse(b_pred, b_true)
    r_mae_all = sample_mae(r_pred, r_true)
    r_mse_all = sample_mse(r_pred, r_true)

    rows = []
    for idx in common:
        bi = b_map[idx]
        ri = r_map[idx]
        rows.append((idx, float(diff[idx]), float(b_mae_all[bi]), float(b_mse_all[bi]), float(r_mae_all[ri]), float(r_mse_all[ri])))

    rows.sort(key=lambda x: x[1], reverse=True)
    n = len(rows)

    def agg(sub):
        bmae = np.mean([x[2] for x in sub])
        bmse = np.mean([x[3] for x in sub])
        rmae = np.mean([x[4] for x in sub])
        rmse = np.mean([x[5] for x in sub])
        return bmae, bmse, rmae, rmse

    overall = agg(rows)
    out = {
        "dataset": dataset,
        "total_aligned_samples": n,
        "baseline_results_dir": str(baseline_results),
        "retrieval_results_dir": str(retrieval_results),
        "difficulty_file": str(difficulty_file),
        "overall": {
            "backbone_mae": float(overall[0]),
            "retrieval_mae": float(overall[2]),
            "mae_improvement_pct": float((overall[0] - overall[2]) / max(overall[0], 1e-12) * 100.0),
            "backbone_mse": float(overall[1]),
            "retrieval_mse": float(overall[3]),
            "mse_improvement_pct": float((overall[1] - overall[3]) / max(overall[1], 1e-12) * 100.0),
        },
        "topk_percent_results": [],
    }

    for p in percents:
        k = max(1, int(n * (p / 100.0)))
        sub = rows[:k]
        bmae, bmse, rmae, rmse = agg(sub)
        out["topk_percent_results"].append({
            "top_percent": p,
            "num_samples": k,
            "difficulty_threshold_min": float(sub[-1][1]),
            "backbone_mae": float(bmae),
            "retrieval_mae": float(rmae),
            "mae_improvement_pct": float((bmae - rmae) / max(bmae, 1e-12) * 100.0),
            "backbone_mse": float(bmse),
            "retrieval_mse": float(rmse),
            "mse_improvement_pct": float((bmse - rmse) / max(bmse, 1e-12) * 100.0),
        })

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--baseline-results", required=True)
    ap.add_argument("--retrieval-results", required=True)
    ap.add_argument("--difficulty-file", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--percents", nargs="+", type=int, default=[10, 20, 30, 40, 50])
    args = ap.parse_args()

    result = analyze(
        dataset=args.dataset,
        baseline_results=Path(args.baseline_results),
        retrieval_results=Path(args.retrieval_results),
        difficulty_file=Path(args.difficulty_file),
        percents=args.percents,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
