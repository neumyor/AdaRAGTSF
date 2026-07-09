#!/usr/bin/env python3
"""Add timestamp, regime, channel, and retrieval-neighbor features to score files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Augment TS-Hardness score NPZ files with auxiliary features.")
    ap.add_argument("--score-file", required=True, type=Path)
    ap.add_argument("--dataset-kind", required=True, choices=["custom", "ETTh1", "ETTm1"])
    ap.add_argument("--csv-path", required=True, type=Path)
    ap.add_argument("--seq-len", type=int, default=96)
    ap.add_argument("--pred-len", type=int, default=24)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--target", default="OT")
    ap.add_argument("--baseline-results", type=Path)
    ap.add_argument("--retrieval-results", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    return ap.parse_args()


def _split_borders(kind: str, n: int, seq_len: int, split: str) -> Tuple[int, int]:
    split_id = {"train": 0, "val": 1, "test": 2}[split]
    if kind == "ETTh1":
        border1s = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    elif kind == "ETTm1":
        border1s = [0, 12 * 30 * 24 * 4 - seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    else:
        num_train = int(n * 0.7)
        num_test = int(n * 0.2)
        num_val = n - num_train - num_test
        border1s = [0, num_train - seq_len, n - num_test - seq_len]
        border2s = [num_train, num_train + num_val, n]
    return int(border1s[split_id]), int(border2s[split_id])


def _load_scaled_frame(csv_path: Path, kind: str, target: str, seq_len: int, split: str):
    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        raise ValueError(f"{csv_path} must contain a date column.")
    if target not in df.columns:
        raise ValueError(f"{csv_path} must contain target column {target!r}.")
    if kind == "custom":
        cols = list(df.columns)
        cols.remove(target)
        cols.remove("date")
        df = df[["date"] + cols + [target]]

    values = df.drop(columns=["date"]).astype("float32").to_numpy()
    border1, border2 = _split_borders(kind, len(df), seq_len, split)
    train_border1, train_border2 = _split_borders(kind, len(df), seq_len, "train")
    scaler = StandardScaler()
    scaler.fit(values[train_border1:train_border2])
    scaled = scaler.transform(values).astype(np.float32)
    dates = pd.to_datetime(df["date"])
    return scaled, dates, border1, border2


def _cyc(value: np.ndarray, period: float) -> Tuple[np.ndarray, np.ndarray]:
    radians = 2.0 * np.pi * value.astype(np.float32) / float(period)
    return np.sin(radians).astype(np.float32), np.cos(radians).astype(np.float32)


def _timestamp_features(dates: pd.Series, raw_rows: np.ndarray, seq_len: int, pred_len: int) -> Dict[str, np.ndarray]:
    input_end = dates.iloc[raw_rows + seq_len - 1].reset_index(drop=True)
    pred_start = dates.iloc[raw_rows + seq_len].reset_index(drop=True)
    pred_end = dates.iloc[raw_rows + seq_len + pred_len - 1].reset_index(drop=True)
    horizon_rows = raw_rows[:, None] + seq_len + np.arange(pred_len, dtype=np.int64)[None, :]
    horizon_dates = pd.to_datetime(dates.iloc[horizon_rows.reshape(-1)].to_numpy()).to_series().reset_index(drop=True)

    out: Dict[str, np.ndarray] = {}
    for prefix, stamp in (("time_input_end", input_end), ("time_pred_start", pred_start)):
        hour_sin, hour_cos = _cyc(stamp.dt.hour.to_numpy(), 24.0)
        dow_sin, dow_cos = _cyc(stamp.dt.weekday.to_numpy(), 7.0)
        month_sin, month_cos = _cyc(stamp.dt.month.to_numpy() - 1, 12.0)
        out[f"{prefix}_hour_sin"] = hour_sin
        out[f"{prefix}_hour_cos"] = hour_cos
        out[f"{prefix}_dow_sin"] = dow_sin
        out[f"{prefix}_dow_cos"] = dow_cos
        out[f"{prefix}_month_sin"] = month_sin
        out[f"{prefix}_month_cos"] = month_cos

    h_hour_sin, h_hour_cos = _cyc(horizon_dates.dt.hour.to_numpy(), 24.0)
    h_dow_sin, h_dow_cos = _cyc(horizon_dates.dt.weekday.to_numpy(), 7.0)
    out["time_pred_horizon_hour_sin_mean"] = h_hour_sin.reshape(raw_rows.shape[0], pred_len).mean(axis=1)
    out["time_pred_horizon_hour_cos_mean"] = h_hour_cos.reshape(raw_rows.shape[0], pred_len).mean(axis=1)
    out["time_pred_horizon_dow_sin_mean"] = h_dow_sin.reshape(raw_rows.shape[0], pred_len).mean(axis=1)
    out["time_pred_horizon_dow_cos_mean"] = h_dow_cos.reshape(raw_rows.shape[0], pred_len).mean(axis=1)

    split_len = max(int(raw_rows.max() - raw_rows.min() + 1), 1)
    out["pos_split_frac"] = ((raw_rows - raw_rows.min()) / split_len).astype(np.float32)
    out["pos_pred_cross_day"] = (pred_start.dt.date.to_numpy() != pred_end.dt.date.to_numpy()).astype(np.float32)
    out["pos_pred_cross_week"] = (
        pred_start.dt.isocalendar().week.to_numpy() != pred_end.dt.isocalendar().week.to_numpy()
    ).astype(np.float32)
    out["pos_pred_cross_month"] = (pred_start.dt.month.to_numpy() != pred_end.dt.month.to_numpy()).astype(np.float32)
    out["pos_input_end_hour_to_day_end"] = ((23 - input_end.dt.hour.to_numpy()) / 23.0).astype(np.float32)
    return out


def _window_stack(data: np.ndarray, raw_rows: np.ndarray, seq_len: int) -> np.ndarray:
    return np.stack([data[int(i) : int(i) + seq_len] for i in raw_rows.tolist()], axis=0).astype(np.float32)


def _regime_features(data: np.ndarray, raw_rows: np.ndarray, seq_len: int) -> Dict[str, np.ndarray]:
    x = _window_stack(data, raw_rows, seq_len)
    first = x[:, : seq_len // 2]
    second = x[:, seq_len // 2 :]
    recent = x[:, -max(2, seq_len // 4) :]
    context = x[:, : -max(2, seq_len // 4)]
    slope = (x[:, -1, :] - x[:, 0, :]) / max(seq_len - 1, 1)
    diff = np.diff(x, axis=1)
    channel_std = np.std(x, axis=1)
    return {
        "regime_abs_level_mean": np.mean(np.abs(np.mean(x, axis=1)), axis=1).astype(np.float32),
        "regime_std_mean": np.mean(channel_std, axis=1).astype(np.float32),
        "regime_slope_abs_mean": np.mean(np.abs(slope), axis=1).astype(np.float32),
        "regime_diff_std_mean": np.mean(np.std(diff, axis=1), axis=1).astype(np.float32),
        "regime_half_shift_abs_mean": np.mean(np.abs(np.mean(second, axis=1) - np.mean(first, axis=1)), axis=1).astype(np.float32),
        "regime_recent_shift_abs_mean": np.mean(np.abs(np.mean(recent, axis=1) - np.mean(context, axis=1)), axis=1).astype(np.float32),
        "channel_input_std_std": np.std(channel_std, axis=1).astype(np.float32),
        "channel_input_slope_abs_max": np.max(np.abs(slope), axis=1).astype(np.float32),
    }


def _load_prediction_delta_channels(
    baseline_results: Path | None,
    retrieval_results: Path | None,
    split: str,
    query_indices: np.ndarray,
) -> Dict[str, np.ndarray]:
    zeros = np.zeros(query_indices.shape[0], dtype=np.float32)
    if baseline_results is None or retrieval_results is None:
        return {
            "channel_pred_delta_mae_max": zeros,
            "channel_pred_delta_mae_std": zeros,
            "channel_pred_delta_mse_max": zeros,
            "channel_pred_delta_mse_std": zeros,
        }
    b_pred = np.load(baseline_results / f"{split}_pred.npy", allow_pickle=False).astype(np.float32)
    r_pred = np.load(retrieval_results / f"{split}_pred.npy", allow_pickle=False).astype(np.float32)
    b_idx = np.load(baseline_results / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    r_idx = np.load(retrieval_results / f"{split}_indices.npy", allow_pickle=False).astype(np.int64)
    bmap = {int(v): i for i, v in enumerate(b_idx.tolist())}
    rmap = {int(v): i for i, v in enumerate(r_idx.tolist())}
    b_rows = np.asarray([bmap[int(i)] for i in query_indices.tolist()], dtype=np.int64)
    r_rows = np.asarray([rmap[int(i)] for i in query_indices.tolist()], dtype=np.int64)
    delta = b_pred[b_rows] - r_pred[r_rows]
    mae_ch = np.mean(np.abs(delta), axis=1)
    mse_ch = np.mean(np.square(delta), axis=1)
    return {
        "channel_pred_delta_mae_max": np.max(mae_ch, axis=1).astype(np.float32),
        "channel_pred_delta_mae_std": np.std(mae_ch, axis=1).astype(np.float32),
        "channel_pred_delta_mse_max": np.max(mse_ch, axis=1).astype(np.float32),
        "channel_pred_delta_mse_std": np.std(mse_ch, axis=1).astype(np.float32),
    }


def _neighbor_features(
    data: np.ndarray,
    raw_rows: np.ndarray,
    query_indices: np.ndarray,
    retrieval_results: Path | None,
    split: str,
    seq_len: int,
) -> Dict[str, np.ndarray]:
    zeros = np.zeros(query_indices.shape[0], dtype=np.float32)
    names = ["neighbor_hist_mae", "neighbor_hist_mse", "neighbor_hist_corr", "neighbor_fut_mae_to_retrieval_pred"]
    if retrieval_results is None:
        return {name: zeros for name in names}
    hist_path = retrieval_results / f"{split}_neighbor_hist.npy"
    fut_path = retrieval_results / f"{split}_neighbor_fut.npy"
    pred_path = retrieval_results / f"{split}_pred.npy"
    idx_path = retrieval_results / f"{split}_indices.npy"
    if not hist_path.exists() or not fut_path.exists() or not pred_path.exists() or not idx_path.exists():
        return {name: zeros for name in names}

    hist = np.load(hist_path, allow_pickle=False).astype(np.float32)
    fut = np.load(fut_path, allow_pickle=False).astype(np.float32)
    pred = np.load(pred_path, allow_pickle=False).astype(np.float32)
    idx = np.load(idx_path, allow_pickle=False).astype(np.int64)
    imap = {int(v): i for i, v in enumerate(idx.tolist())}
    rows = np.asarray([imap[int(i)] for i in query_indices.tolist()], dtype=np.int64)
    query = _window_stack(data, raw_rows, seq_len)
    hist_sel = hist[rows]
    fut_sel = fut[rows]
    pred_sel = pred[rows]
    diff = query - hist_sel
    q_flat = query.reshape(query.shape[0], -1)
    h_flat = hist_sel.reshape(hist_sel.shape[0], -1)
    q_center = q_flat - q_flat.mean(axis=1, keepdims=True)
    h_center = h_flat - h_flat.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(q_center, axis=1) * np.linalg.norm(h_center, axis=1)
    corr = np.sum(q_center * h_center, axis=1) / np.clip(denom, 1.0e-8, None)
    return {
        "neighbor_hist_mae": np.mean(np.abs(diff), axis=(1, 2)).astype(np.float32),
        "neighbor_hist_mse": np.mean(np.square(diff), axis=(1, 2)).astype(np.float32),
        "neighbor_hist_corr": corr.astype(np.float32),
        "neighbor_fut_mae_to_retrieval_pred": np.mean(np.abs(fut_sel - pred_sel), axis=(1, 2)).astype(np.float32),
    }


def augment(args: argparse.Namespace) -> Dict[str, float]:
    payload = np.load(args.score_file, allow_pickle=False)
    query_indices = payload["query_indices"].astype(np.int64)
    data, dates, border1, border2 = _load_scaled_frame(
        args.csv_path, args.dataset_kind, args.target, args.seq_len, args.split
    )
    raw_rows = border1 + query_indices
    max_needed = int(raw_rows.max() + args.seq_len + args.pred_len)
    if max_needed > data.shape[0] or int(raw_rows.min()) < border1:
        raise ValueError(f"Query indices exceed split/data bounds: need row {max_needed}, data has {data.shape[0]}")

    out_payload = {key: payload[key] for key in payload.files}
    features: Dict[str, np.ndarray] = {}
    features.update(_timestamp_features(dates, raw_rows, args.seq_len, args.pred_len))
    features.update(_regime_features(data, raw_rows, args.seq_len))
    features.update(_load_prediction_delta_channels(args.baseline_results, args.retrieval_results, args.split, query_indices))
    features.update(_neighbor_features(data, raw_rows, query_indices, args.retrieval_results, args.split, args.seq_len))
    for key, value in features.items():
        out_payload[key] = np.nan_to_num(value.astype(np.float32), copy=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **out_payload)
    return {
        "num_samples": float(query_indices.shape[0]),
        "num_features_added": float(len(features)),
        "split_start_row": float(border1),
        "split_end_row": float(border2),
    }


def main() -> None:
    args = parse_args()
    summary = augment(args)
    print(args.output)
    print(summary)


if __name__ == "__main__":
    main()
