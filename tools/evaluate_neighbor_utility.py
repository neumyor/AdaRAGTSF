#!/usr/bin/env python3
"""Run the E0 neighbor-future transferability audit.

E0a is a quarantined retrospective check of saved test neighbors. E0b is the
decision-bearing validation audit: it builds a global multichannel train-only
retrieval corpus and applies strict complete-window causal filtering.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Mapping

import numpy as np
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from run import _load_args_from_yaml
from tools.tail_synthesis_utils import (
    align_and_average_neighbor_futures,
    build_joint_history_embedding,
    causal_topk_neighbors,
    collect_windows,
    random_causal_neighbors,
    sample_errors,
    summarize_error_groups,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E0 retrieval-neighbor future utility audit")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--baseline-results", required=True, type=Path)
    parser.add_argument("--retrieval-results", required=True, type=Path)
    parser.add_argument("--val-hardness", type=Path, default=None)
    parser.add_argument("--test-hardness", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--details-output", type=Path, default=None)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--kb-stride", type=int, default=8)
    parser.add_argument("--tail-percent", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--query-chunk-size", type=int, default=256)
    return parser.parse_args()


def _top_mask(values: np.ndarray, percent: float) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = np.flatnonzero(np.isfinite(scores))
    mask = np.zeros(scores.size, dtype=bool)
    if finite.size == 0:
        return mask
    count = max(1, int(np.ceil(finite.size * float(percent) / 100.0)))
    chosen = finite[np.argsort(scores[finite])[-count:]]
    mask[chosen] = True
    return mask


def _load_score(path: Path | None, key: str, expected: int) -> np.ndarray | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as bundle:
        if key not in bundle:
            raise KeyError(f"{resolved} has no score named {key}")
        score = np.asarray(bundle[key], dtype=np.float32).reshape(-1)
        indices = np.asarray(bundle.get("query_indices", np.arange(score.size)), dtype=np.int64)
    if score.size != expected or indices.size != expected:
        raise ValueError(f"Hardness rows do not match split: {score.size}/{indices.size} vs {expected}")
    if not np.array_equal(indices, np.arange(expected, dtype=np.int64)):
        aligned = np.full(expected, np.nan, dtype=np.float32)
        aligned[indices] = score
        score = aligned
    return score


def _seasonal_naive(histories: np.ndarray, pred_len: int, period: int = 24) -> np.ndarray:
    histories = np.asarray(histories, dtype=np.float32)
    period = max(1, min(int(period), histories.shape[1]))
    tail = histories[:, -period:, :]
    repeats = int(np.ceil(pred_len / period))
    return np.tile(tail, (1, repeats, 1))[:, :pred_len, :].copy()


def _last_value(histories: np.ndarray, pred_len: int) -> np.ndarray:
    return np.repeat(np.asarray(histories, dtype=np.float32)[:, -1:, :], pred_len, axis=1)


def _improvement(control: float, method: float) -> float:
    if not np.isfinite(control) or not np.isfinite(method) or abs(control) < 1.0e-12:
        return float("nan")
    return float(100.0 * (control - method) / control)


def _add_improvements(
    summary: Dict[str, Dict[str, Dict[str, float | int]]],
    method: str,
    control: str,
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for group, methods in summary.items():
        out[group] = {
            metric: _improvement(float(methods[control][metric]), float(methods[method][metric]))
            for metric in ("mae", "mse")
        }
    return out


def _finite_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    value = spearmanr(x[mask], y[mask]).correlation
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def _retrospective_test_audit(
    train_histories: np.ndarray,
    train_futures: np.ndarray,
    train_starts: np.ndarray,
    test_histories: np.ndarray,
    test_futures: np.ndarray,
    test_starts: np.ndarray,
    retrieval_results: Path,
    test_hardness: np.ndarray | None,
    window_span: int,
    tail_percent: float,
    seed: int,
) -> Dict[str, Any]:
    neighbor_hist = np.load(retrieval_results / "test_neighbor_hist.npy", allow_pickle=False)
    neighbor_fut = np.load(retrieval_results / "test_neighbor_fut.npy", allow_pickle=False)
    indices = np.load(retrieval_results / "test_indices.npy", allow_pickle=False).astype(np.int64)
    if neighbor_hist.shape != test_histories[indices].shape or neighbor_fut.shape != test_futures[indices].shape:
        raise ValueError("Saved legacy neighbors do not align with the test dataset")

    query_x = test_histories[indices]
    query_y = test_futures[indices]
    query_ts = test_starts[indices]
    identity = np.arange(indices.size, dtype=np.int64)[:, None]
    legacy_pred, _ = align_and_average_neighbor_futures(
        query_x, neighbor_hist, neighbor_fut, identity
    )
    random_idx = random_causal_neighbors(
        train_starts, query_ts, window_span=window_span, topk=1, seed=seed + 11
    )
    random_pred, _ = align_and_average_neighbor_futures(
        query_x, train_histories, train_futures, random_idx
    )
    errors = {
        "legacy_saved_top1": sample_errors(legacy_pred, query_y),
        "random_top1": sample_errors(random_pred, query_y),
        "seasonal_naive": sample_errors(_seasonal_naive(query_x, query_y.shape[1]), query_y),
        "last_value": sample_errors(_last_value(query_x, query_y.shape[1]), query_y),
    }
    groups = {"overall": np.ones(indices.size, dtype=bool)}
    if test_hardness is not None:
        aligned_hardness = test_hardness[indices]
        groups["legacy_hardness_top20"] = _top_mask(aligned_hardness, tail_percent)
    summary = summarize_error_groups(errors, groups)
    return {
        "role": "retrospective_quarantined_test_diagnostic",
        "may_drive_method_decisions": False,
        "methods": summary,
        "legacy_vs_random_improvement_pct": _add_improvements(
            summary, "legacy_saved_top1", "random_top1"
        ),
    }


def _validation_audit(
    train_histories: np.ndarray,
    train_futures: np.ndarray,
    train_starts: np.ndarray,
    val_histories: np.ndarray,
    val_futures: np.ndarray,
    val_starts: np.ndarray,
    val_hardness: np.ndarray | None,
    seq_len: int,
    pred_len: int,
    topk: int,
    kb_stride: int,
    tail_percent: float,
    seed: int,
    query_chunk_size: int,
) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    corpus_rows = np.arange(0, train_histories.shape[0], int(kb_stride), dtype=np.int64)
    corpus_x = train_histories[corpus_rows]
    corpus_y = train_futures[corpus_rows]
    corpus_ts = train_starts[corpus_rows]

    t0 = perf_counter()
    corpus_embedding, val_embedding, embedding_meta = build_joint_history_embedding(corpus_x, val_histories)
    embedding_seconds = perf_counter() - t0
    t1 = perf_counter()
    neighbor_idx, neighbor_dist = causal_topk_neighbors(
        corpus_embedding,
        val_embedding,
        corpus_ts,
        val_starts,
        window_span=seq_len + pred_len,
        topk=topk,
        query_chunk_size=query_chunk_size,
    )
    retrieval_seconds = perf_counter() - t1
    if np.any(np.sum(neighbor_idx >= 0, axis=1) < topk):
        raise RuntimeError("Validation causal pool did not provide top-k neighbors for every query")

    true_top1, count_top1 = align_and_average_neighbor_futures(
        val_histories, corpus_x, corpus_y, neighbor_idx, topk=1
    )
    true_topk, count_topk = align_and_average_neighbor_futures(
        val_histories, corpus_x, corpus_y, neighbor_idx, topk=topk
    )
    random_idx = random_causal_neighbors(
        corpus_ts,
        val_starts,
        window_span=seq_len + pred_len,
        topk=topk,
        seed=seed + 29,
    )
    random_topk, random_counts = align_and_average_neighbor_futures(
        val_histories, corpus_x, corpus_y, random_idx, topk=topk
    )
    errors = {
        "retrieved_top1": sample_errors(true_top1, val_futures),
        "retrieved_topk_mean": sample_errors(true_topk, val_futures),
        "random_topk_mean": sample_errors(random_topk, val_futures),
        "seasonal_naive": sample_errors(_seasonal_naive(val_histories, pred_len), val_futures),
        "last_value": sample_errors(_last_value(val_histories, pred_len), val_futures),
    }

    density = np.mean(neighbor_dist, axis=1).astype(np.float32)
    density_tail = _top_mask(density, tail_percent)
    groups = {
        "overall": np.ones(val_histories.shape[0], dtype=bool),
        "density_top20": density_tail,
    }
    if val_hardness is not None:
        hardness_tail = _top_mask(val_hardness, tail_percent)
        groups["legacy_train_error_hardness_top20"] = hardness_tail
        groups["density_and_legacy_hardness_top20"] = density_tail & hardness_tail
    summary = summarize_error_groups(errors, groups)
    improvements = _add_improvements(summary, "retrieved_topk_mean", "random_topk_mean")
    gate = {
        "rule": "validation retrieved-topk MAE beats random-topk by >=5% overall and is positive on density top20",
        "overall_mae_improvement_pct": improvements["overall"]["mae"],
        "density_top20_mae_improvement_pct": improvements["density_top20"]["mae"],
    }
    gate["passed"] = bool(
        gate["overall_mae_improvement_pct"] >= 5.0
        and gate["density_top20_mae_improvement_pct"] > 0.0
    )

    valid_neighbor = neighbor_idx[:, 0] >= 0
    top1_future_error = errors["retrieved_top1"]["mae"]
    report = {
        "role": "decision_bearing_train_only_retrieval_validation_audit",
        "may_drive_method_decisions": True,
        "corpus": {
            "real_train_windows": int(train_histories.shape[0]),
            "retrieval_windows": int(corpus_x.shape[0]),
            "kb_stride": int(kb_stride),
            "window_span": int(seq_len + pred_len),
            "strict_causal_rule": "corpus_start + seq_len + pred_len <= query_start",
        },
        "embedding": embedding_meta,
        "timings_seconds": {
            "embedding": float(embedding_seconds),
            "retrieval": float(retrieval_seconds),
        },
        "neighbor_counts": {
            "top1_min": int(count_top1.min()),
            "topk_min": int(count_topk.min()),
            "random_min": int(random_counts.min()),
        },
        "history_distance_vs_top1_future_mae_spearman": _finite_spearman(
            neighbor_dist[:, 0][valid_neighbor], top1_future_error[valid_neighbor]
        ),
        "methods": summary,
        "retrieved_topk_vs_random_improvement_pct": improvements,
        "gate": gate,
    }
    details = {
        "val_neighbor_indices_in_corpus": neighbor_idx,
        "val_neighbor_dataset_indices": np.where(neighbor_idx >= 0, corpus_rows[neighbor_idx], -1),
        "val_neighbor_distances": neighbor_dist,
        "val_density": density,
        "val_density_top20": density_tail,
        "val_retrieved_top1_mae": errors["retrieved_top1"]["mae"],
        "val_retrieved_topk_mae": errors["retrieved_topk_mean"]["mae"],
        "val_random_topk_mae": errors["random_topk_mean"]["mae"],
    }
    if val_hardness is not None:
        details["val_legacy_hardness"] = val_hardness
    return report, details


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def main() -> None:
    cli = parse_args()
    if cli.topk <= 0 or cli.kb_stride <= 0:
        raise ValueError("topk and kb-stride must be positive")
    args = _load_args_from_yaml(str(cli.config))
    args.num_workers = 0
    args.augmentation_ratio = 0.0

    train_dataset, _ = data_provider(args, "train")
    val_dataset, _ = data_provider(args, "val")
    test_dataset, _ = data_provider(args, "test")
    train_x, train_y, train_starts = collect_windows(train_dataset)
    val_x, val_y, val_starts = collect_windows(val_dataset)
    test_x, test_y, test_starts = collect_windows(test_dataset)

    val_hardness = _load_score(cli.val_hardness, "ts_hardness", val_x.shape[0])
    test_hardness = _load_score(cli.test_hardness, "ts_hardness", test_x.shape[0])
    baseline_results = cli.baseline_results.expanduser().resolve()
    retrieval_results = cli.retrieval_results.expanduser().resolve()
    for path in (baseline_results, retrieval_results):
        if not path.is_dir():
            raise FileNotFoundError(path)

    t0 = perf_counter()
    retrospective = _retrospective_test_audit(
        train_x,
        train_y,
        train_starts,
        test_x,
        test_y,
        test_starts,
        retrieval_results,
        test_hardness,
        int(args.seq_len + args.pred_len),
        cli.tail_percent,
        cli.seed,
    )
    retrospective_seconds = perf_counter() - t0
    validation, details = _validation_audit(
        train_x,
        train_y,
        train_starts,
        val_x,
        val_y,
        val_starts,
        val_hardness,
        int(args.seq_len),
        int(args.pred_len),
        cli.topk,
        cli.kb_stride,
        cli.tail_percent,
        cli.seed,
        cli.query_chunk_size,
    )

    output = cli.output.expanduser().resolve()
    details_output = (
        cli.details_output.expanduser().resolve()
        if cli.details_output is not None
        else output.with_suffix(".npz")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    details_output.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "experiment_id": "SYN-E0",
        "dataset": str(args.data),
        "config": str(cli.config.expanduser().resolve()),
        "protocol": {
            "seq_len": int(args.seq_len),
            "pred_len": int(args.pred_len),
            "channels": int(args.enc_in),
            "topk": int(cli.topk),
            "kb_stride": int(cli.kb_stride),
            "tail_percent": float(cli.tail_percent),
            "seed": int(cli.seed),
            "alignment": "per-channel location-scale estimated from histories only",
        },
        "split_sizes": {
            "train": int(train_x.shape[0]),
            "val": int(val_x.shape[0]),
            "test": int(test_x.shape[0]),
        },
        "e0a": retrospective,
        "e0b": validation,
        "timings_seconds": {"e0a": float(retrospective_seconds)},
        "details_output": str(details_output),
    }
    output.write_text(json.dumps(_json_ready(report), indent=2, ensure_ascii=False) + "\n")
    np.savez_compressed(details_output, **details)
    print(json.dumps(_json_ready(report["e0b"]["gate"]), indent=2, ensure_ascii=False))
    print(f"Wrote {output}")
    print(f"Wrote {details_output}")


if __name__ == "__main__":
    main()
