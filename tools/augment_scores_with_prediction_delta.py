#!/usr/bin/env python3
"""Add retrieval-aware prediction-delta features to hardness score files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Augment score NPZ with baseline-vs-retrieval prediction deltas.")
    ap.add_argument("--score-file", required=True, type=Path)
    ap.add_argument("--baseline-results", required=True, type=Path)
    ap.add_argument("--retrieval-results", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", required=True, type=Path)
    return ap.parse_args()


def _load_predictions(result_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    pred = np.load(result_dir / f"{split}_pred.npy", allow_pickle=False)
    idx = np.load(result_dir / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    if pred.shape[0] != idx.shape[0]:
        raise ValueError(f"{result_dir}/{split}: prediction rows and indices differ")
    return pred.astype(np.float32, copy=False), idx


def augment_score_file(
    score_file: Path,
    baseline_results: Path,
    retrieval_results: Path,
    split: str,
    output: Path,
) -> Dict[str, float]:
    payload = np.load(score_file, allow_pickle=False)
    query_indices = payload["query_indices"].astype(np.int64)
    baseline_pred, baseline_idx = _load_predictions(baseline_results, split)
    retrieval_pred, retrieval_idx = _load_predictions(retrieval_results, split)
    bmap = {int(v): i for i, v in enumerate(baseline_idx.tolist())}
    rmap = {int(v): i for i, v in enumerate(retrieval_idx.tolist())}

    missing = [int(i) for i in query_indices.tolist() if int(i) not in bmap or int(i) not in rmap]
    if missing:
        raise RuntimeError(f"{len(missing)} score indices are missing from prediction bundles; first={missing[:5]}")

    b_rows = np.asarray([bmap[int(i)] for i in query_indices.tolist()], dtype=np.int64)
    r_rows = np.asarray([rmap[int(i)] for i in query_indices.tolist()], dtype=np.int64)
    delta = baseline_pred[b_rows] - retrieval_pred[r_rows]
    pred_delta_mae = np.mean(np.abs(delta), axis=(1, 2)).astype(np.float32)
    pred_delta_mse = np.mean(np.square(delta), axis=(1, 2)).astype(np.float32)

    out_payload = {key: payload[key] for key in payload.files}
    out_payload["pred_delta_mae"] = pred_delta_mae
    out_payload["pred_delta_mse"] = pred_delta_mse
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **out_payload)
    return {
        "num_samples": float(query_indices.shape[0]),
        "pred_delta_mae_mean": float(np.mean(pred_delta_mae)),
        "pred_delta_mse_mean": float(np.mean(pred_delta_mse)),
    }


def main() -> None:
    args = parse_args()
    summary = augment_score_file(
        score_file=args.score_file.expanduser().resolve(),
        baseline_results=args.baseline_results.expanduser().resolve(),
        retrieval_results=args.retrieval_results.expanduser().resolve(),
        split=args.split,
        output=args.output.expanduser().resolve(),
    )
    print(args.output)
    print(summary)


if __name__ == "__main__":
    main()
