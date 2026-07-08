#!/usr/bin/env python3
"""Evaluate TS-Hardness estimates against observed forecasting errors.

This tool compares an unlabeled-style hardness estimate, built from reference
windows plus model-specific historical losses, to the observed errors in a query
split. It is intended for Weather/ETT-style forecasting result bundles produced
by `run.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from run import _load_args_from_yaml
from tools.error_metrics_utils import compute_sample_errors
from tools.ts_hardness_utils import (
    TSHardnessConfig,
    estimate_ts_hardness,
    evaluate_hardness_scores,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate TS-Hardness against true model prediction errors."
    )
    ap.add_argument("--config", required=True, help="YAML config used to build dataset windows.")
    ap.add_argument(
        "--results-dir",
        required=True,
        type=Path,
        help="Directory containing train/val/test prediction bundles from run.py.",
    )
    ap.add_argument(
        "--dataset-label",
        default=None,
        help="Label written into the output JSON; defaults to args.data_path stem.",
    )
    ap.add_argument(
        "--root-path",
        default=None,
        help="Optional override for args.root_path, useful for resources/all_datasets.",
    )
    ap.add_argument(
        "--data-path",
        default=None,
        help="Optional override for args.data_path.",
    )
    ap.add_argument(
        "--reference-splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val", "test"],
        help="Splits used as reference windows with known model losses.",
    )
    ap.add_argument(
        "--query-split",
        default="test",
        choices=["train", "val", "test"],
        help="Split whose hardness scores are evaluated.",
    )
    ap.add_argument("--metric", default="mae", choices=["mae", "mse", "rmse"])
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--raw-points", type=int, default=32)
    ap.add_argument("--acf-lags", type=int, default=24)
    ap.add_argument("--freq-bins", type=int, default=24)
    ap.add_argument("--trend-points", type=int, default=16)
    ap.add_argument("--bandwidth", type=float, default=None)
    ap.add_argument("--query-chunk-size", type=int, default=512)
    ap.add_argument("--max-reference-samples", type=int, default=None)
    ap.add_argument("--max-query-samples", type=int, default=None)
    ap.add_argument("--sample-seed", type=int, default=2026)
    ap.add_argument("--top-percents", nargs="+", type=int, default=[10, 20, 30])
    ap.add_argument("--output", required=True, type=Path, help="Path to output JSON report.")
    ap.add_argument(
        "--score-output",
        type=Path,
        default=None,
        help="Optional NPZ path for per-query hardness scores; defaults to output path with .npz suffix.",
    )
    return ap.parse_args()


def _load_split_bundle(results_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_path = results_dir / f"{split}_pred.npy"
    true_path = results_dir / f"{split}_true.npy"
    idx_path = results_dir / f"{split}_indices.npy"
    missing = [str(p) for p in (pred_path, true_path, idx_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing result bundle files for split={split}: {missing}")
    pred = np.load(pred_path, allow_pickle=False)
    true = np.load(true_path, allow_pickle=False)
    idx = np.load(idx_path, allow_pickle=False).astype(np.int64)
    if pred.shape != true.shape:
        raise ValueError(f"{split}: pred/true shape mismatch {pred.shape} vs {true.shape}")
    if pred.shape[0] != idx.shape[0]:
        raise ValueError(f"{split}: prediction rows and indices differ {pred.shape[0]} vs {idx.shape[0]}")
    return pred, true, idx


def _select_rows(n: int, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit <= 0 or limit >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    rows = rng.choice(n, size=int(limit), replace=False)
    rows.sort()
    return rows.astype(np.int64)


def _load_dataset_windows(args, split: str, indices: np.ndarray) -> np.ndarray:
    dataset, _ = data_provider(args, flag=split)
    windows = []
    for idx in indices.astype(np.int64, copy=False):
        if idx < 0 or idx >= len(dataset):
            raise IndexError(f"{split}: sample index {idx} is outside dataset length {len(dataset)}")
        _, seq_x, *_ = dataset[int(idx)]
        windows.append(np.asarray(seq_x, dtype=np.float32))
    if not windows:
        return np.empty((0, args.seq_len, args.enc_in), dtype=np.float32)
    return np.stack(windows, axis=0).astype(np.float32, copy=False)


def _collect_split_records(
    args,
    results_dir: Path,
    split: str,
    metric: str,
    max_samples: int | None,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred, true, indices = _load_split_bundle(results_dir, split)
    rows = _select_rows(indices.shape[0], max_samples, seed)
    pred = pred[rows]
    true = true[rows]
    indices = indices[rows]
    errors = compute_sample_errors(pred, true, metric=metric).astype(np.float32)
    windows = _load_dataset_windows(args, split, indices)
    if windows.shape[0] != errors.shape[0]:
        raise RuntimeError(f"{split}: window/error alignment failed")
    return windows, errors, indices


def _merge_reference_splits(
    args,
    results_dir: Path,
    splits: Iterable[str],
    metric: str,
    max_samples: int | None,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    windows_list: List[np.ndarray] = []
    errors_list: List[np.ndarray] = []
    counts: Dict[str, int] = {}
    split_names = list(splits)
    per_split_limit = None
    if max_samples is not None and max_samples > 0:
        per_split_limit = max(1, int(np.ceil(max_samples / max(1, len(split_names)))))
    for pos, split in enumerate(split_names):
        windows, errors, _ = _collect_split_records(
            args,
            results_dir,
            split,
            metric,
            per_split_limit,
            seed + pos,
        )
        windows_list.append(windows)
        errors_list.append(errors)
        counts[split] = int(errors.shape[0])
    if not windows_list:
        raise ValueError("At least one reference split is required.")
    ref_windows = np.concatenate(windows_list, axis=0)
    ref_errors = np.concatenate(errors_list, axis=0)
    if max_samples is not None and max_samples > 0 and ref_errors.shape[0] > max_samples:
        rows = _select_rows(ref_errors.shape[0], max_samples, seed + 991)
        ref_windows = ref_windows[rows]
        ref_errors = ref_errors[rows]
    return ref_windows, ref_errors, counts


def _dataset_label(args, explicit: str | None) -> str:
    if explicit:
        return explicit
    stem = Path(str(getattr(args, "data_path", "dataset"))).stem
    return stem or str(getattr(args, "data", "dataset"))


def _make_config(cli: argparse.Namespace) -> TSHardnessConfig:
    return TSHardnessConfig(
        topk=cli.topk,
        raw_points=cli.raw_points,
        acf_lags=cli.acf_lags,
        freq_bins=cli.freq_bins,
        trend_points=cli.trend_points,
        bandwidth=cli.bandwidth,
        query_chunk_size=cli.query_chunk_size,
    )


def main() -> None:
    cli = parse_args()
    args = _load_args_from_yaml(cli.config)
    if cli.root_path is not None:
        args.root_path = cli.root_path
    if cli.data_path is not None:
        args.data_path = cli.data_path
    # Deterministic direct indexing; dataloader worker count is irrelevant here.
    args.num_workers = 0

    results_dir = cli.results_dir.expanduser().resolve()
    t0 = perf_counter()
    ref_windows, ref_errors, ref_counts = _merge_reference_splits(
        args,
        results_dir,
        cli.reference_splits,
        cli.metric,
        cli.max_reference_samples,
        cli.sample_seed,
    )
    query_windows, query_errors, query_indices = _collect_split_records(
        args,
        results_dir,
        cli.query_split,
        cli.metric,
        cli.max_query_samples,
        cli.sample_seed + 1009,
    )
    load_seconds = perf_counter() - t0

    cfg = _make_config(cli)
    tsh = estimate_ts_hardness(ref_windows, ref_errors, query_windows, cfg)

    # Baselines and upper bound.
    raw_cfg = _make_config(cli)
    raw_cfg.weights_raw = 1.0
    raw_cfg.weights_acf = 0.0
    raw_cfg.weights_freq = 0.0
    raw_cfg.weights_trend = 0.0
    raw_cfg.weights_stats = 0.0
    raw_score = estimate_ts_hardness(ref_windows, ref_errors, query_windows, raw_cfg)

    scores = {
        "ts_hardness": tsh.score,
        "ts_local_risk": tsh.local_risk,
        "ts_novelty": tsh.novelty,
        "raw_local_risk": raw_score.local_risk,
        "raw_novelty": raw_score.novelty,
        "oracle_true_error": query_errors,
    }
    metrics = evaluate_hardness_scores(scores, query_errors, cli.top_percents)

    report = {
        "dataset": _dataset_label(args, cli.dataset_label),
        "config": str(Path(cli.config).expanduser().resolve()),
        "results_dir": str(results_dir),
        "data": {
            "data": args.data,
            "root_path": args.root_path,
            "data_path": args.data_path,
            "features": args.features,
            "target": args.target,
            "seq_len": int(args.seq_len),
            "pred_len": int(args.pred_len),
            "enc_in": int(args.enc_in),
        },
        "reference": {
            "splits": list(cli.reference_splits),
            "counts_by_split": ref_counts,
            "total": int(ref_errors.shape[0]),
            "metric": cli.metric,
        },
        "query": {
            "split": cli.query_split,
            "total": int(query_errors.shape[0]),
            "indices_min": int(query_indices.min()) if query_indices.size else None,
            "indices_max": int(query_indices.max()) if query_indices.size else None,
            "true_error_mean": float(query_errors.mean()) if query_errors.size else 0.0,
            "true_error_std": float(query_errors.std()) if query_errors.size else 0.0,
        },
        "metrics": metrics,
        "timings": {
            "load_seconds": float(load_seconds),
            "ts_hardness": tsh.timings,
            "raw_baseline": raw_score.timings,
        },
        "estimator_config": tsh.config,
    }

    cli.output.parent.mkdir(parents=True, exist_ok=True)
    score_output = cli.score_output or cli.output.with_suffix(".npz")
    score_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        score_output,
        query_indices=query_indices.astype(np.int64, copy=False),
        true_error=query_errors.astype(np.float32, copy=False),
        ts_hardness=tsh.score.astype(np.float32, copy=False),
        ts_local_risk=tsh.local_risk.astype(np.float32, copy=False),
        ts_novelty=tsh.novelty.astype(np.float32, copy=False),
        ts_n_eff=tsh.n_eff.astype(np.float32, copy=False),
        raw_local_risk=raw_score.local_risk.astype(np.float32, copy=False),
        raw_novelty=raw_score.novelty.astype(np.float32, copy=False),
    )
    report["score_output"] = str(score_output)
    cli.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(cli.output)


if __name__ == "__main__":
    main()
