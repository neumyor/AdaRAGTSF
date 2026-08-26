#!/usr/bin/env python3
"""Execute the SYN-E1 retrieval-augmented tail-synthesis protocol.

The runner is intentionally independent of ``run.py`` because it must train the
same forecast architecture from multiple offline-augmented datasets while
fixing optimizer update counts and keeping test evaluation closed until the
validation-only generic-augmentation selection is frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from models import TSMixer
from tools.tail_synthesis_utils import (
    build_joint_history_embedding,
    causal_topk_neighbors,
    collect_windows,
    random_causal_neighbors,
    sample_errors,
)


GROUPS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval-augmented tail synthesis experiments")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--stage",
        choices=("all", "prepare", "select", "run", "summarize"),
        default="all",
    )
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(dict(payload)), indent=2, ensure_ascii=False) + "\n")


def _load_config(path: Path) -> tuple[Dict[str, Any], str]:
    resolved = path.expanduser().resolve()
    raw = resolved.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {resolved}")
    return config, hashlib.sha256(raw).hexdigest()[:12]


def _data_args(config: Mapping[str, Any]) -> SimpleNamespace:
    values = {**config["data"], **config["window"]}
    values.setdefault("batch_size", int(config["training"]["batch_size"]))
    values.setdefault("num_workers", 0)
    values.setdefault("augmentation_ratio", 0.0)
    return SimpleNamespace(**values)


def _model_args(config: Mapping[str, Any], channels: int) -> SimpleNamespace:
    model = config["model"]
    window = config["window"]
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=int(window["seq_len"]),
        pred_len=int(window["pred_len"]),
        enc_in=int(channels),
        d_model=int(model["d_model"]),
        dropout=float(model["dropout"]),
        e_layers=int(model["e_layers"]),
    )


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _predict(model: torch.nn.Module, histories: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, histories.shape[0], int(batch_size)):
            batch = torch.from_numpy(histories[start : start + int(batch_size)]).float()
            pred = model(batch, None, None, None)
            outputs.append(pred.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0,), dtype=np.float32)


def _train_fixed_updates(
    histories: np.ndarray,
    futures: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    updates: int,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    _set_seed(seed)
    train_cfg = config["training"]
    model = TSMixer.Model(_model_args(config, histories.shape[2])).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    rng = np.random.default_rng(int(seed) + 101)
    batch_size = int(train_cfg["batch_size"])
    recent_losses = []
    started = perf_counter()
    model.train()
    order = rng.permutation(histories.shape[0])
    cursor = 0
    for step in range(int(updates)):
        pieces = []
        remaining = batch_size
        while remaining > 0:
            available = order.size - cursor
            take = min(remaining, available)
            pieces.append(order[cursor : cursor + take])
            cursor += take
            remaining -= take
            if cursor == order.size:
                order = rng.permutation(histories.shape[0])
                cursor = 0
        rows = np.concatenate(pieces)
        batch_x = torch.from_numpy(histories[rows]).float()
        batch_y = torch.from_numpy(futures[rows]).float()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch_x, None, None, None)
        loss = torch.mean((prediction - batch_y) ** 2)
        loss.backward()
        optimizer.step()
        recent_losses.append(float(loss.detach().cpu()))
        if (step + 1) % 100 == 0:
            print(f"  update {step + 1}/{updates}: mse={np.mean(recent_losses[-100:]):.6f}", flush=True)
    elapsed = perf_counter() - started
    return model, {
        "updates": int(updates),
        "examples_per_update": batch_size,
        "sample_draws": int(updates * batch_size),
        "sampling": "shuffled_cycles_without_replacement",
        "final_100_update_mse": float(np.mean(recent_losses[-100:])),
        "wall_seconds": float(elapsed),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def _train_epoch_baseline(
    histories: np.ndarray,
    futures: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    epochs: int,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    _set_seed(seed)
    train_cfg = config["training"]
    model = TSMixer.Model(_model_args(config, histories.shape[2])).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    rng = np.random.default_rng(int(seed) + 103)
    batch_size = int(train_cfg["batch_size"])
    losses = []
    updates = 0
    started = perf_counter()
    for _ in range(int(epochs)):
        order = rng.permutation(histories.shape[0])
        model.train()
        for start in range(0, order.size, batch_size):
            rows = order[start : start + batch_size]
            batch_x = torch.from_numpy(histories[rows]).float()
            batch_y = torch.from_numpy(futures[rows]).float()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x, None, None, None)
            loss = torch.mean((prediction - batch_y) ** 2)
            loss.backward()
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach().cpu()))
    elapsed = perf_counter() - started
    return model, {
        "epochs": int(epochs),
        "updates": int(updates),
        "examples_per_update": batch_size,
        "sample_draws": int(epochs * histories.shape[0]),
        "final_100_update_mse": float(np.mean(losses[-100:])),
        "wall_seconds": float(elapsed),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def _top_mask(values: np.ndarray, percent: float, eligible: np.ndarray | None = None) -> np.ndarray:
    score = np.asarray(values, dtype=np.float32).reshape(-1)
    valid = np.isfinite(score)
    if eligible is not None:
        valid &= np.asarray(eligible, dtype=bool)
    rows = np.flatnonzero(valid)
    mask = np.zeros(score.size, dtype=bool)
    if rows.size == 0:
        return mask
    count = max(1, int(np.ceil(rows.size * float(percent) / 100.0)))
    chosen = rows[np.argsort(score[rows])[-count:]]
    mask[chosen] = True
    return mask


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    value = spearmanr(left[mask], right[mask]).correlation
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def _build_oof_errors(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, list[Dict[str, Any]]]:
    tail_cfg = config["tail"]
    folds = int(tail_cfg["oof_folds"])
    warmup = int(np.floor(train_x.shape[0] * float(tail_cfg["oof_warmup_fraction"])))
    edges = np.linspace(warmup, train_x.shape[0], folds + 1).round().astype(np.int64)
    span = int(config["window"]["seq_len"] + config["window"]["pred_len"])
    errors = np.full(train_x.shape[0], np.nan, dtype=np.float32)
    summaries = []
    for fold in range(folds):
        val_start = int(edges[fold])
        val_end = int(edges[fold + 1])
        first_query_start = int(train_starts[val_start])
        train_rows = np.flatnonzero(train_starts + span <= first_query_start)
        val_rows = np.arange(val_start, val_end, dtype=np.int64)
        if train_rows.size == 0 or val_rows.size == 0:
            raise RuntimeError(f"OOF fold {fold} has no train/validation rows")
        fold_seed = 4100 + fold
        print(
            f"OOF fold {fold + 1}/{folds}: train={train_rows.size}, val={val_rows.size}, "
            f"updates={tail_cfg['oof_updates']}",
            flush=True,
        )
        model, training = _train_fixed_updates(
            train_x[train_rows],
            train_y[train_rows],
            config,
            seed=fold_seed,
            updates=int(tail_cfg["oof_updates"]),
        )
        prediction = _predict(model, train_x[val_rows], int(config["training"]["eval_batch_size"]))
        fold_errors = sample_errors(prediction, train_y[val_rows])["mae"]
        errors[val_rows] = fold_errors
        summaries.append(
            {
                "fold": fold + 1,
                "seed": fold_seed,
                "train_rows": int(train_rows.size),
                "val_start": val_start,
                "val_end": val_end,
                "val_rows": int(val_rows.size),
                "mae": float(np.mean(fold_errors)),
                "training": training,
            }
        )
    return errors, summaries


def _profile_masks(
    density: np.ndarray,
    hardness: np.ndarray,
    density_threshold: float,
    hardness_threshold: float,
    tail_percents: Iterable[int],
) -> Dict[str, np.ndarray]:
    density_fixed = np.isfinite(density) & (density >= density_threshold)
    hardness_fixed = np.isfinite(hardness) & (hardness >= hardness_threshold)
    masks: Dict[str, np.ndarray] = {
        "overall": np.ones(density.size, dtype=bool),
        "density_fixed": density_fixed,
        "hard_fixed": hardness_fixed,
        "rare_hard_fixed": density_fixed & hardness_fixed,
        "head_fixed": ~density_fixed & ~hardness_fixed,
    }
    for percent in tail_percents:
        density_ranked = _top_mask(density, float(percent))
        hard_ranked = _top_mask(hardness, float(percent))
        masks[f"density_ranked{percent}"] = density_ranked
        masks[f"hard_ranked{percent}"] = hard_ranked
        masks[f"rare_hard_ranked{percent}"] = density_ranked & hard_ranked
    return masks


def _prepare_profile(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_starts: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    test_starts: np.ndarray,
    config: Mapping[str, Any],
    profile_dir: Path,
    force: bool,
) -> Dict[str, np.ndarray]:
    profile_path = profile_dir / "profile.npz"
    summary_path = profile_dir / "summary.json"
    if profile_path.exists() and summary_path.exists() and not force:
        print(f"Reusing tail profile: {profile_path}")
        with np.load(profile_path, allow_pickle=False) as bundle:
            return {key: np.asarray(bundle[key]) for key in bundle.files}

    profile_dir.mkdir(parents=True, exist_ok=True)
    oof_errors, oof_summary = _build_oof_errors(train_x, train_y, train_starts, config)
    oof_mask = np.isfinite(oof_errors)
    if np.count_nonzero(oof_mask) < 100:
        raise RuntimeError("Too few OOF errors to fit a hardness estimator")

    all_x = np.concatenate([train_x, val_x, test_x], axis=0)
    _, all_hard_embedding, hard_embedding_meta = build_joint_history_embedding(train_x[oof_mask], all_x)
    train_hard_embedding = all_hard_embedding[: train_x.shape[0]]
    val_hard_embedding = all_hard_embedding[train_x.shape[0] : train_x.shape[0] + val_x.shape[0]]
    test_hard_embedding = all_hard_embedding[-test_x.shape[0] :]
    hardness_model = Ridge(alpha=float(config["tail"]["hardness_ridge_alpha"]))
    hardness_model.fit(train_hard_embedding[oof_mask], oof_errors[oof_mask])
    train_hardness = np.maximum(hardness_model.predict(train_hard_embedding), 0.0).astype(np.float32)
    val_hardness = np.maximum(hardness_model.predict(val_hard_embedding), 0.0).astype(np.float32)
    test_hardness = np.maximum(hardness_model.predict(test_hard_embedding), 0.0).astype(np.float32)

    retrieval_cfg = config["retrieval"]
    stride = int(retrieval_cfg["kb_stride"])
    topk = int(retrieval_cfg["topk"])
    corpus_rows = np.arange(0, train_x.shape[0], stride, dtype=np.int64)
    corpus_x = train_x[corpus_rows]
    corpus_ts = train_starts[corpus_rows]
    corpus_embedding, all_density_embedding, density_embedding_meta = build_joint_history_embedding(corpus_x, all_x)
    train_density_embedding = all_density_embedding[: train_x.shape[0]]
    val_density_embedding = all_density_embedding[train_x.shape[0] : train_x.shape[0] + val_x.shape[0]]
    test_density_embedding = all_density_embedding[-test_x.shape[0] :]
    span = int(config["window"]["seq_len"] + config["window"]["pred_len"])
    retrieval_kwargs = {
        "corpus_embeddings": corpus_embedding,
        "corpus_starts": corpus_ts,
        "window_span": span,
        "topk": topk,
        "query_chunk_size": int(retrieval_cfg["query_chunk_size"]),
    }
    train_neighbors_corpus, train_distances = causal_topk_neighbors(
        query_embeddings=train_density_embedding,
        query_starts=train_starts,
        **retrieval_kwargs,
    )
    val_neighbors_corpus, val_distances = causal_topk_neighbors(
        query_embeddings=val_density_embedding,
        query_starts=val_starts,
        **retrieval_kwargs,
    )
    test_neighbors_corpus, test_distances = causal_topk_neighbors(
        query_embeddings=test_density_embedding,
        query_starts=test_starts,
        **retrieval_kwargs,
    )
    train_valid = np.all(train_neighbors_corpus >= 0, axis=1)
    if np.count_nonzero(train_valid) < train_x.shape[0] // 2:
        raise RuntimeError("Strict causal retrieval left too few train seeds with top-k neighbors")
    train_density = np.where(train_valid, np.mean(train_distances, axis=1), np.nan).astype(np.float32)
    val_density = np.mean(val_distances, axis=1).astype(np.float32)
    test_density = np.mean(test_distances, axis=1).astype(np.float32)
    percent = float(config["tail"]["percent"])
    density_threshold = float(np.nanquantile(train_density[train_valid], 1.0 - percent / 100.0))
    hardness_threshold = float(np.quantile(train_hardness[train_valid], 1.0 - percent / 100.0))
    oof_seed_eligible = train_valid & oof_mask
    oof_seed_threshold = float(np.quantile(oof_errors[oof_seed_eligible], 1.0 - percent / 100.0))
    train_density_tail = train_valid & (train_density >= density_threshold)
    train_hard_tail = oof_seed_eligible & (oof_errors >= oof_seed_threshold)
    train_tail = train_density_tail | train_hard_tail
    train_rare_hard = train_density_tail & train_hard_tail
    train_neighbors_dataset = np.where(
        train_neighbors_corpus >= 0,
        corpus_rows[np.maximum(train_neighbors_corpus, 0)],
        -1,
    )
    val_neighbors_dataset = corpus_rows[val_neighbors_corpus]
    test_neighbors_dataset = corpus_rows[test_neighbors_corpus]

    arrays: Dict[str, np.ndarray] = {
        "corpus_rows": corpus_rows,
        "train_oof_errors": oof_errors,
        "train_hardness": train_hardness,
        "val_hardness": val_hardness,
        "test_hardness": test_hardness,
        "train_density": train_density,
        "val_density": val_density,
        "test_density": test_density,
        "train_valid_retrieval": train_valid,
        "train_density_tail": train_density_tail,
        "train_hard_tail": train_hard_tail,
        "train_rare_hard": train_rare_hard,
        "train_tail": train_tail,
        "train_neighbors": train_neighbors_dataset,
        "val_neighbors": val_neighbors_dataset,
        "test_neighbors": test_neighbors_dataset,
        "density_threshold": np.asarray(density_threshold, dtype=np.float32),
        "hardness_threshold": np.asarray(hardness_threshold, dtype=np.float32),
        "oof_seed_threshold": np.asarray(oof_seed_threshold, dtype=np.float32),
    }
    np.savez_compressed(profile_path, **arrays)

    val_baseline = _last_value(val_x, val_y.shape[1])
    test_baseline = _last_value(test_x, test_y.shape[1])
    val_true_error = sample_errors(val_baseline, val_y)["mae"]
    test_true_error = sample_errors(test_baseline, test_y)["mae"]
    summary = {
        "status": "OBSERVED",
        "strict_causal_rule": "corpus_start + seq_len + pred_len <= query_start",
        "counts": {
            "train": int(train_x.shape[0]),
            "train_valid_retrieval": int(np.count_nonzero(train_valid)),
            "density_tail": int(np.count_nonzero(train_density_tail)),
            "hard_tail": int(np.count_nonzero(train_hard_tail)),
            "rare_hard": int(np.count_nonzero(train_rare_hard)),
            "tail_union": int(np.count_nonzero(train_tail)),
        },
        "thresholds": {
            "density": density_threshold,
            "direct_oof_seed_hardness": oof_seed_threshold,
            "history_only_evaluation_hardness": hardness_threshold,
        },
        "oof": {
            "coverage": int(np.count_nonzero(oof_mask)),
            "folds": oof_summary,
            "ridge_alpha": float(config["tail"]["hardness_ridge_alpha"]),
            "ridge_train_spearman": _finite_spearman(train_hardness[oof_mask], oof_errors[oof_mask]),
            "train_seed_hardness": "direct blocked OOF error on OOF-covered windows",
            "evaluation_hardness": "ridge prediction from history only",
        },
        "diagnostic_only_last_value_error_spearman": {
            "val_density": _finite_spearman(val_density, val_true_error),
            "val_hardness": _finite_spearman(val_hardness, val_true_error),
            "test_density": _finite_spearman(test_density, test_true_error),
            "test_hardness": _finite_spearman(test_hardness, test_true_error),
        },
        "embedding": {"density": density_embedding_meta, "hardness": hard_embedding_meta},
        "artifacts": {"profile": str(profile_path)},
    }
    _write_json(summary_path, summary)
    return arrays


def _last_value(histories: np.ndarray, pred_len: int) -> np.ndarray:
    return np.repeat(np.asarray(histories, dtype=np.float32)[:, -1:, :], int(pred_len), axis=1)


def _align_neighbors(
    seed_x: np.ndarray,
    neighbor_x: np.ndarray,
    neighbor_y: np.ndarray,
    eps: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    seed_mean = seed_x.mean(axis=0, keepdims=True)
    seed_std = np.clip(seed_x.std(axis=0, keepdims=True), eps, None)
    neighbor_mean = neighbor_x.mean(axis=1, keepdims=True)
    neighbor_std = np.clip(neighbor_x.std(axis=1, keepdims=True), eps, None)
    aligned_x = (neighbor_x - neighbor_mean) / neighbor_std * seed_std[None, :, :] + seed_mean[None, :, :]
    aligned_y = (neighbor_y - neighbor_mean) / neighbor_std * seed_std[None, :, :] + seed_mean[None, :, :]
    return aligned_x.astype(np.float32), aligned_y.astype(np.float32)


def _neighbor_mix_synthesis(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    neighbor_rows: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray, list[Dict[str, Any]]]:
    synth_cfg = config["synthesis"]
    rng = np.random.default_rng(int(seed) + (701 if method == "retrieved" else 907))
    synthetic_x = np.empty((seed_rows.size, *train_x.shape[1:]), dtype=np.float32)
    synthetic_y = np.empty((seed_rows.size, *train_y.shape[1:]), dtype=np.float32)
    lineage = []
    for pos, seed_row in enumerate(seed_rows):
        available = neighbor_rows[int(seed_row)]
        available = available[available >= 0]
        if available.size == 0:
            raise RuntimeError(f"Seed {seed_row} has no eligible {method} neighbors")
        count = int(
            rng.integers(
                int(synth_cfg["neighbor_count_min"]),
                int(synth_cfg["neighbor_count_max"]) + 1,
            )
        )
        chosen = rng.choice(available, size=count, replace=available.size < count).astype(np.int64)
        weights = rng.dirichlet(np.full(count, float(synth_cfg["dirichlet_alpha"]))).astype(np.float32)
        aligned_x, aligned_y = _align_neighbors(train_x[int(seed_row)], train_x[chosen], train_y[chosen])
        neighbor_x = np.sum(weights[:, None, None] * aligned_x, axis=0)
        neighbor_y = np.sum(weights[:, None, None] * aligned_y, axis=0)
        lam = float(rng.uniform(float(synth_cfg["lambda_min"]), float(synth_cfg["lambda_max"])))
        synthetic_x[pos] = lam * train_x[int(seed_row)] + (1.0 - lam) * neighbor_x
        synthetic_y[pos] = lam * train_y[int(seed_row)] + (1.0 - lam) * neighbor_y
        lineage.append(
            {
                "synthetic_index": pos,
                "seed_row": int(seed_row),
                "neighbor_rows": chosen.tolist(),
                "neighbor_weights": weights.tolist(),
                "lambda": lam,
                "method": method,
            }
        )
    return synthetic_x, synthetic_y, lineage


def _generic_synthesis(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    candidate: str,
    config: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[Dict[str, Any]]]:
    synth_cfg = config["synthesis"]
    rng = np.random.default_rng(int(seed) + 1201)
    seed_x = train_x[seed_rows].copy()
    seed_y = train_y[seed_rows].copy()
    lineage = []
    if candidate == "jitter":
        scale = np.clip(seed_x.std(axis=1, keepdims=True), 1.0e-6, None)
        full_noise = rng.normal(size=(seed_rows.size, seed_x.shape[1] + seed_y.shape[1], seed_x.shape[2])).astype(np.float32)
        full_noise *= float(synth_cfg["jitter_ratio"]) * scale
        synthetic_x = seed_x + full_noise[:, : seed_x.shape[1]]
        synthetic_y = seed_y + full_noise[:, seed_x.shape[1] :]
    elif candidate == "scaling":
        factors = rng.normal(1.0, float(synth_cfg["scaling_std"]), size=(seed_rows.size, 1, seed_x.shape[2])).astype(np.float32)
        synthetic_x = seed_x * factors
        synthetic_y = seed_y * factors
    elif candidate == "global_mixup":
        partners = rng.integers(0, train_x.shape[0], size=seed_rows.size)
        lam = rng.uniform(
            float(synth_cfg["lambda_min"]),
            float(synth_cfg["lambda_max"]),
            size=(seed_rows.size, 1, 1),
        ).astype(np.float32)
        synthetic_x = lam * seed_x + (1.0 - lam) * train_x[partners]
        synthetic_y = lam * seed_y + (1.0 - lam) * train_y[partners]
    else:
        raise ValueError(f"Unknown generic augmentation candidate: {candidate}")
    for pos, seed_row in enumerate(seed_rows):
        lineage.append({"synthetic_index": pos, "seed_row": int(seed_row), "method": candidate})
    return synthetic_x.astype(np.float32), synthetic_y.astype(np.float32), lineage


def _quality_summary(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed_rows: np.ndarray,
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
) -> Dict[str, Any]:
    real_window = np.concatenate([train_x[seed_rows], train_y[seed_rows]], axis=1)
    synthetic_window = np.concatenate([synthetic_x, synthetic_y], axis=1)
    rms_to_seed = np.sqrt(np.mean((synthetic_window - real_window) ** 2, axis=(1, 2)))
    train_min = np.min(np.concatenate([train_x, train_y], axis=1), axis=(0, 1))
    train_max = np.max(np.concatenate([train_x, train_y], axis=1), axis=(0, 1))
    outside = (synthetic_window < train_min[None, None, :]) | (synthetic_window > train_max[None, None, :])
    real_corr = np.corrcoef(real_window.transpose(2, 0, 1).reshape(real_window.shape[2], -1))
    synthetic_corr = np.corrcoef(synthetic_window.transpose(2, 0, 1).reshape(synthetic_window.shape[2], -1))
    return {
        "samples": int(synthetic_x.shape[0]),
        "exact_seed_copy_rate": float(np.mean(rms_to_seed < 1.0e-7)),
        "near_seed_copy_rate_1e-4": float(np.mean(rms_to_seed < 1.0e-4)),
        "rms_to_seed_mean": float(np.mean(rms_to_seed)),
        "rms_to_seed_p05": float(np.quantile(rms_to_seed, 0.05)),
        "range_violation_rate": float(np.mean(outside)),
        "cross_channel_corr_frobenius": float(np.linalg.norm(synthetic_corr - real_corr, ord="fro")),
    }


def _make_synthetic_group(
    group: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    profile: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    seed: int,
    selected_generic: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Dict[str, Any]], Dict[str, Any]]:
    tail_rows = np.flatnonzero(profile["train_tail"])
    budget = max(1, int(round(tail_rows.size * float(config["synthesis"]["budget_ratio"]))))
    rng = np.random.default_rng(int(seed) + 503)
    seed_rows = rng.choice(tail_rows, size=budget, replace=budget > tail_rows.size).astype(np.int64)
    if group == "B2":
        synthetic_x = train_x[seed_rows].copy()
        synthetic_y = train_y[seed_rows].copy()
        lineage = [
            {"synthetic_index": pos, "seed_row": int(row), "method": "duplicate"}
            for pos, row in enumerate(seed_rows)
        ]
    elif group == "B3":
        if selected_generic is None:
            raise RuntimeError("B3 requires a validation-selected generic augmentation")
        synthetic_x, synthetic_y, lineage = _generic_synthesis(
            train_x, train_y, seed_rows, selected_generic, config, seed
        )
    elif group == "B4":
        corpus_rows = np.asarray(profile["corpus_rows"], dtype=np.int64)
        random_corpus = random_causal_neighbors(
            train_starts[corpus_rows],
            train_starts,
            window_span=int(config["window"]["seq_len"] + config["window"]["pred_len"]),
            topk=int(config["retrieval"]["topk"]),
            seed=int(seed) + 1709,
        )
        random_rows = np.where(random_corpus >= 0, corpus_rows[np.maximum(random_corpus, 0)], -1)
        synthetic_x, synthetic_y, lineage = _neighbor_mix_synthesis(
            train_x, train_y, seed_rows, random_rows, config, seed, method="random_neighbor"
        )
    elif group == "B5":
        eligible = np.flatnonzero(profile["train_valid_retrieval"])
        seed_rows = rng.choice(eligible, size=budget, replace=budget > eligible.size).astype(np.int64)
        synthetic_x, synthetic_y, lineage = _neighbor_mix_synthesis(
            train_x,
            train_y,
            seed_rows,
            np.asarray(profile["train_neighbors"], dtype=np.int64),
            config,
            seed,
            method="retrieved_all_sample",
        )
    elif group == "B6":
        synthetic_x, synthetic_y, lineage = _neighbor_mix_synthesis(
            train_x,
            train_y,
            seed_rows,
            np.asarray(profile["train_neighbors"], dtype=np.int64),
            config,
            seed,
            method="retrieved_tail",
        )
    else:
        raise ValueError(f"Group {group} has no synthetic dataset")
    quality = _quality_summary(train_x, train_y, seed_rows, synthetic_x, synthetic_y)
    return synthetic_x, synthetic_y, seed_rows, lineage, quality


def _metric_summary(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    errors = sample_errors(predictions, targets)
    summary: Dict[str, Any] = {}
    for name, raw_mask in masks.items():
        mask = np.asarray(raw_mask, dtype=bool)
        selected = mask & np.isfinite(errors["mae"])
        if not np.any(selected):
            summary[name] = {"num_samples": 0, "mae": None, "mse": None}
            continue
        summary[name] = {
            "num_samples": int(np.count_nonzero(selected)),
            "mae": float(np.mean(errors["mae"][selected])),
            "mse": float(np.mean(errors["mse"][selected])),
            "sample_mae_p90": float(np.quantile(errors["mae"][selected], 0.90)),
            "sample_mae_p95": float(np.quantile(errors["mae"][selected], 0.95)),
        }
    summary["overall"]["per_channel_mae"] = np.mean(np.abs(predictions - targets), axis=(0, 1)).tolist()
    return summary, errors


def _evaluation_masks(
    density: np.ndarray,
    hardness: np.ndarray,
    profile: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    return _profile_masks(
        density=np.asarray(density, dtype=np.float32),
        hardness=np.asarray(hardness, dtype=np.float32),
        density_threshold=float(np.asarray(profile["density_threshold"])),
        hardness_threshold=float(np.asarray(profile["hardness_threshold"])),
        tail_percents=config["evaluation"]["tail_percents"],
    )


def _write_lineage(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(_json_ready(dict(row)), ensure_ascii=False) + "\n" for row in rows))


def _run_model_group(
    group: str,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    profile: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    run_dir: Path,
    selected_generic: str | None,
    evaluate_test: bool,
    force: bool,
) -> Dict[str, Any]:
    result_path = run_dir / "results.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    synthetic_x = synthetic_y = seed_rows = None
    lineage: list[Dict[str, Any]] = []
    quality = None
    if group in {"B2", "B3", "B4", "B5", "B6"}:
        synthetic_x, synthetic_y, seed_rows, lineage, quality = _make_synthetic_group(
            group,
            train_x,
            train_y,
            train_starts,
            profile,
            config,
            seed,
            selected_generic,
        )
        fit_x = np.concatenate([train_x, synthetic_x], axis=0)
        fit_y = np.concatenate([train_y, synthetic_y], axis=0)
        np.savez_compressed(
            run_dir / "synthetic.npz",
            histories=synthetic_x,
            futures=synthetic_y,
            seed_rows=seed_rows,
        )
        _write_lineage(run_dir / "lineage.jsonl", lineage)
    else:
        fit_x, fit_y = train_x, train_y

    print(
        f"Training {group} seed={seed}: real={train_x.shape[0]}, synthetic={fit_x.shape[0] - train_x.shape[0]}",
        flush=True,
    )
    if group == "B0":
        model, training = _train_epoch_baseline(
            fit_x,
            fit_y,
            config,
            seed,
            epochs=int(config["training"]["baseline_epochs"]),
        )
    else:
        model, training = _train_fixed_updates(
            fit_x,
            fit_y,
            config,
            seed,
            updates=int(config["training"]["fixed_updates"]),
        )
    torch.save(model.state_dict(), run_dir / "checkpoint.pth")
    val_prediction = _predict(model, val_x, int(config["training"]["eval_batch_size"]))
    val_masks = _evaluation_masks(profile["val_density"], profile["val_hardness"], profile, config)
    val_metrics, val_errors = _metric_summary(val_prediction, val_y, val_masks)
    arrays: Dict[str, np.ndarray] = {
        "val_pred": val_prediction,
        "val_true": val_y,
        "val_sample_mae": val_errors["mae"],
        "val_sample_mse": val_errors["mse"],
    }
    result: Dict[str, Any] = {
        "group": group,
        "seed": int(seed),
        "selected_generic": selected_generic if group == "B3" else None,
        "train": {
            "real_samples": int(train_x.shape[0]),
            "synthetic_samples": int(fit_x.shape[0] - train_x.shape[0]),
            "total_samples": int(fit_x.shape[0]),
            **training,
        },
        "synthetic_quality": quality,
        "val": {"metrics": val_metrics},
        "test_evaluated": bool(evaluate_test),
    }
    if evaluate_test:
        test_prediction = _predict(model, test_x, int(config["training"]["eval_batch_size"]))
        test_masks = _evaluation_masks(profile["test_density"], profile["test_hardness"], profile, config)
        test_metrics, test_errors = _metric_summary(test_prediction, test_y, test_masks)
        arrays.update(
            {
                "test_pred": test_prediction,
                "test_true": test_y,
                "test_sample_mae": test_errors["mae"],
                "test_sample_mse": test_errors["mse"],
            }
        )
        result["test"] = {"metrics": test_metrics}
    np.savez_compressed(run_dir / "predictions.npz", **arrays)
    _write_json(result_path, result)
    return result


def _select_generic_augmentation(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_starts: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    profile: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    experiment_root: Path,
    force: bool,
) -> str:
    selection_path = experiment_root / "generic_selection.json"
    if selection_path.exists() and not force:
        return str(json.loads(selection_path.read_text())["selected"])
    seed = int(config["experiment"]["augmentation_selection_seed"])
    candidates = list(config["synthesis"]["generic_candidates"])
    results = {}
    for candidate in candidates:
        candidate_dir = experiment_root / "selection" / candidate
        result = _run_model_group(
            "B3",
            seed,
            train_x,
            train_y,
            train_starts,
            val_x,
            val_y,
            np.empty((0, *val_x.shape[1:]), dtype=np.float32),
            np.empty((0, *val_y.shape[1:]), dtype=np.float32),
            profile,
            config,
            candidate_dir,
            selected_generic=candidate,
            evaluate_test=False,
            force=force,
        )
        metric = result["val"]["metrics"]["rare_hard_ranked20"]["mae"]
        overall = result["val"]["metrics"]["overall"]["mae"]
        results[candidate] = {"rare_hard_ranked20_mae": metric, "overall_mae": overall}
    selected = min(candidates, key=lambda name: (results[name]["rare_hard_ranked20_mae"], results[name]["overall_mae"]))
    _write_json(
        selection_path,
        {
            "selection_split": "val",
            "test_accessed": False,
            "seed": seed,
            "criterion": "lowest rare_hard_ranked20 MAE, then overall MAE",
            "candidates": results,
            "selected": selected,
        },
    )
    print(f"Selected generic augmentation: {selected}")
    return selected


def _relative_improvement(control: float, method: float) -> float:
    return float(100.0 * (control - method) / control)


def _block_bootstrap_improvement(
    method_errors: np.ndarray,
    control_errors: np.ndarray,
    block_length: int,
    replicates: int,
    seed: int,
) -> Dict[str, float]:
    method = np.asarray(method_errors, dtype=np.float64)
    control = np.asarray(control_errors, dtype=np.float64)
    if method.shape != control.shape or method.ndim != 1:
        raise ValueError("Bootstrap error arrays must be aligned vectors")
    count = method.size
    block = min(max(1, int(block_length)), count)
    rng = np.random.default_rng(int(seed))
    starts = np.arange(0, count - block + 1)
    values = np.empty(int(replicates), dtype=np.float64)
    blocks_needed = int(np.ceil(count / block))
    for rep in range(int(replicates)):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        rows = np.concatenate([np.arange(start, start + block) for start in chosen])[:count]
        values[rep] = _relative_improvement(float(np.mean(control[rows])), float(np.mean(method[rows])))
    return {
        "mean_pct": _relative_improvement(float(np.mean(control)), float(np.mean(method))),
        "ci95_low_pct": float(np.quantile(values, 0.025)),
        "ci95_high_pct": float(np.quantile(values, 0.975)),
    }


def _summarize_experiment(
    experiment_root: Path,
    config: Mapping[str, Any],
    groups: Sequence[str],
    profile: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    seeds = [int(seed) for seed in config["experiment"]["seeds"]]
    results: Dict[str, Dict[int, Dict[str, Any]]] = {group: {} for group in groups}
    for group in groups:
        for seed in seeds:
            path = experiment_root / "runs" / group / str(seed) / "results.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing completed E1 result: {path}")
            result = json.loads(path.read_text())
            if not result.get("test_evaluated", False):
                raise RuntimeError(f"Result has no test evaluation: {path}")
            results[group][seed] = result

    key_groups = ("overall", "rare_hard_ranked20", "head_fixed")
    all_metric_groups = tuple(results[groups[0]][seeds[0]]["test"]["metrics"].keys())
    aggregate: Dict[str, Any] = {}
    for group in groups:
        aggregate[group] = {}
        for mask_name in all_metric_groups:
            aggregate[group][mask_name] = {}
            for metric in ("mae", "mse"):
                values = np.asarray(
                    [results[group][seed]["test"]["metrics"][mask_name][metric] for seed in seeds],
                    dtype=np.float64,
                )
                aggregate[group][mask_name][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                    "by_seed": {str(seed): float(value) for seed, value in zip(seeds, values)},
                }

    comparisons: Dict[str, Any] = {}
    sample_mae: Dict[str, Dict[int, np.ndarray]] = {group: {} for group in groups}
    for group in groups:
        for seed in seeds:
            with np.load(
                experiment_root / "runs" / group / str(seed) / "predictions.npz",
                allow_pickle=False,
            ) as bundle:
                sample_mae[group][seed] = np.asarray(bundle["test_sample_mae"], dtype=np.float32)
    if "B6" in groups:
        for control in [name for name in ("B0", "B1", "B2", "B3", "B4", "B5") if name in groups]:
            comparisons[control] = {}
            for mask_name in key_groups:
                comparisons[control][mask_name] = {}
                for metric in ("mae", "mse"):
                    per_seed = {}
                    for seed in seeds:
                        control_value = results[control][seed]["test"]["metrics"][mask_name][metric]
                        method_value = results["B6"][seed]["test"]["metrics"][mask_name][metric]
                        per_seed[str(seed)] = _relative_improvement(control_value, method_value)
                    values = np.asarray(list(per_seed.values()), dtype=np.float64)
                    comparisons[control][mask_name][metric] = {
                        "mean_pct": float(np.mean(values)),
                        "positive_seeds": int(np.count_nonzero(values > 0.0)),
                        "by_seed_pct": per_seed,
                    }

            comparisons[control]["overall_block_bootstrap_mae"] = _block_bootstrap_improvement(
                np.mean(np.stack([sample_mae["B6"][seed] for seed in seeds]), axis=0),
                np.mean(np.stack([sample_mae[control][seed] for seed in seeds]), axis=0),
                block_length=int(config["evaluation"]["bootstrap_block_length"]),
                replicates=int(config["evaluation"]["bootstrap_replicates"]),
                seed=9000 + sum(ord(char) for char in control),
            )

    gate: Dict[str, Any] = {"evaluated": False}
    required_controls = {"B1", "B2", "B3", "B4", "B6"}
    if required_controls.issubset(groups):
        control_tail_means = {
            control: aggregate[control]["rare_hard_ranked20"]["mae"]["mean"]
            for control in ("B2", "B3", "B4")
        }
        strongest_control = min(control_tail_means, key=control_tail_means.get)
        b6_tail = aggregate["B6"]["rare_hard_ranked20"]["mae"]["mean"]
        b1_tail = aggregate["B1"]["rare_hard_ranked20"]["mae"]["mean"]
        b1_tail_mse = aggregate["B1"]["rare_hard_ranked20"]["mse"]["mean"]
        b6_tail_mse = aggregate["B6"]["rare_hard_ranked20"]["mse"]["mean"]
        b1_overall = aggregate["B1"]["overall"]["mae"]["mean"]
        b6_overall = aggregate["B6"]["overall"]["mae"]["mean"]
        b6_vs_b1_seed = comparisons["B1"]["rare_hard_ranked20"]["mae"]
        gate = {
            "evaluated": True,
            "primary_tail_group": "rare_hard_ranked20 (history-only rankings)",
            "strongest_fair_augmentation_control": strongest_control,
            "b6_vs_b1_tail_mae_pct": _relative_improvement(b1_tail, b6_tail),
            "b6_vs_b1_tail_mse_pct": _relative_improvement(b1_tail_mse, b6_tail_mse),
            "b6_vs_b1_overall_mae_pct": _relative_improvement(b1_overall, b6_overall),
            "b6_vs_strongest_control_tail_mae_pct": _relative_improvement(
                control_tail_means[strongest_control], b6_tail
            ),
            "positive_seeds_vs_b1": int(b6_vs_b1_seed["positive_seeds"]),
        }
        gate["passed"] = bool(
            gate["b6_vs_b1_tail_mae_pct"] >= 3.0
            and gate["b6_vs_b1_tail_mse_pct"] > 0.0
            and gate["b6_vs_b1_overall_mae_pct"] >= -0.5
            and gate["b6_vs_strongest_control_tail_mae_pct"] >= 1.0
            and gate["positive_seeds_vs_b1"] >= 2
        )
    method_vs_b1: Dict[str, Any] = {}
    if "B1" in groups:
        b1_errors = np.mean(np.stack([sample_mae["B1"][seed] for seed in seeds]), axis=0)
        for method in [group for group in groups if group != "B1"]:
            method_errors = np.mean(np.stack([sample_mae[method][seed] for seed in seeds]), axis=0)
            method_vs_b1[method] = {
                "overall_mae_pct": _relative_improvement(float(np.mean(b1_errors)), float(np.mean(method_errors))),
                "overall_block_bootstrap_mae": _block_bootstrap_improvement(
                    method_errors,
                    b1_errors,
                    block_length=int(config["evaluation"]["bootstrap_block_length"]),
                    replicates=int(config["evaluation"]["bootstrap_replicates"]),
                    seed=12000 + sum(ord(char) for char in method),
                ),
            }

    detector_diagnostics: Dict[str, Any] = {}
    oracle_diagnostics: Dict[str, Any] = {}
    if "B1" in groups:
        b1_errors = np.mean(np.stack([sample_mae["B1"][seed] for seed in seeds]), axis=0)
        count = max(1, int(np.ceil(b1_errors.size * float(config["tail"]["percent"]) / 100.0)))
        oracle_mask = np.zeros(b1_errors.size, dtype=bool)
        oracle_mask[np.argsort(b1_errors)[-count:]] = True
        for name in ("test_density", "test_hardness"):
            score = np.asarray(profile[name], dtype=np.float32)
            predicted = _top_mask(score, float(config["tail"]["percent"]))
            detector_diagnostics[name] = {
                "spearman_vs_mean_b1_sample_mae": _finite_spearman(score, b1_errors),
                "top20_recall_of_b1_oracle_top20": float(np.count_nonzero(predicted & oracle_mask) / count),
            }
        oracle_diagnostics = {
            "role": "post-hoc diagnostic only; not used for method selection",
            "num_samples": int(count),
            "method_mae": {
                group: float(
                    np.mean(np.mean(np.stack([sample_mae[group][seed] for seed in seeds]), axis=0)[oracle_mask])
                )
                for group in groups
            },
        }
        if "B6" in groups:
            b6_oracle = oracle_diagnostics["method_mae"]["B6"]
            oracle_diagnostics["b6_improvement_pct"] = {
                group: _relative_improvement(value, b6_oracle)
                for group, value in oracle_diagnostics["method_mae"].items()
                if group != "B6"
            }

    quality: Dict[str, Any] = {}
    for group in groups:
        values = [results[group][seed].get("synthetic_quality") for seed in seeds]
        values = [value for value in values if value is not None]
        if not values:
            continue
        quality[group] = {
            key: float(np.mean([float(value[key]) for value in values]))
            for key in values[0]
            if isinstance(values[0][key], (int, float))
        }

    summary = {
        "experiment_id": config["experiment"]["id"],
        "config_hash": experiment_root.name,
        "resolved_config": "resolved_config.yaml",
        "provenance": "provenance.json",
        "status": "OBSERVED",
        "seeds": seeds,
        "groups": list(groups),
        "aggregate": aggregate,
        "b6_improvement_vs_controls": comparisons,
        "method_improvement_vs_b1": method_vs_b1,
        "tail_detector_diagnostics": detector_diagnostics,
        "posthoc_b1_oracle_top20": oracle_diagnostics,
        "synthetic_quality_mean": quality,
        "gate": gate,
    }
    _write_json(experiment_root / "summary.json", summary)
    return summary


def _git_state() -> Dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"error": str(exc)}


def main() -> None:
    cli = parse_args()
    config, config_hash = _load_config(cli.config)
    torch.set_num_threads(int(config["training"]["torch_num_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    args = _data_args(config)
    train_dataset, _ = data_provider(args, "train")
    val_dataset, _ = data_provider(args, "val")
    test_dataset, _ = data_provider(args, "test")
    train_x, train_y, train_starts = collect_windows(train_dataset)
    val_x, val_y, val_starts = collect_windows(val_dataset)
    test_x, test_y, test_starts = collect_windows(test_dataset)

    output_root = (PROJECT_ROOT / str(config["output"]["root"])).resolve()
    dataset_label = str(config["experiment"]["dataset_label"])
    profile_dir = output_root / "tail_profiles" / dataset_label / config_hash
    experiment_root = output_root / "synthesis_runs" / str(config["experiment"]["id"]) / config_hash
    experiment_root.mkdir(parents=True, exist_ok=True)
    (experiment_root / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    _write_json(
        experiment_root / "provenance.json",
        {
            "config": str(cli.config.expanduser().resolve()),
            "config_hash": config_hash,
            "git": _git_state(),
            "split_offsets": {
                "train": int(train_starts[0]),
                "val": int(val_starts[0]),
                "test": int(test_starts[0]),
            },
            "split_sizes": {
                "train": int(train_x.shape[0]),
                "val": int(val_x.shape[0]),
                "test": int(test_x.shape[0]),
            },
        },
    )
    profile = _prepare_profile(
        train_x,
        train_y,
        train_starts,
        val_x,
        val_y,
        val_starts,
        test_x,
        test_y,
        test_starts,
        config,
        profile_dir,
        cli.force,
    )
    if cli.stage == "prepare":
        print(f"Prepared tail profile: {profile_dir}")
        return

    selected_generic = _select_generic_augmentation(
        train_x,
        train_y,
        train_starts,
        val_x,
        val_y,
        profile,
        config,
        experiment_root,
        cli.force,
    )
    if cli.stage == "select":
        print(f"Selected B3 augmentation: {selected_generic}")
        return

    if cli.stage in {"all", "run"}:
        for group in cli.groups:
            for seed in config["experiment"]["seeds"]:
                _run_model_group(
                    group,
                    int(seed),
                    train_x,
                    train_y,
                    train_starts,
                    val_x,
                    val_y,
                    test_x,
                    test_y,
                    profile,
                    config,
                    experiment_root / "runs" / group / str(seed),
                    selected_generic,
                    evaluate_test=True,
                    force=cli.force,
                )
    summary = _summarize_experiment(experiment_root, config, cli.groups, profile)
    print(json.dumps(_json_ready(summary["gate"]), indent=2, ensure_ascii=False))
    print(f"Wrote {experiment_root / 'summary.json'}")


if __name__ == "__main__":
    main()
