#!/usr/bin/env python3
"""可视化并调试 RetrievalBuilder 产生的邻居样本。

该脚本与 `run.py` 共享全部数据/模型参数，通过重新构建 RetrievalBuilder
来检查：
1. 数据集样本是否与 builder 内部缓存一致；
2. builder 预计算的邻居索引是否找到与输入相似的序列；
3. 不同通道/样本的历史与未来序列之间的误差、相关系数；
4. 以图像方式展示输入与邻居之间的差异，便于快速定位检索异常。
5. 可通过指定历史序列首个时间步的时间戳定位具体样本。
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_provider.data_factory import data_provider
from retrieval.retrieval_builder import RetrievalBuilder
from run import build_arg_parser
from models.ConcatRetrievalRA import IdentityModel




def _parse_channels(raw: List[int], total_channels: int) -> List[int]:
    resolved: List[int] = []
    for ch in raw:
        idx = ch if ch >= 0 else total_channels + ch
        if idx < 0 or idx >= total_channels:
            raise ValueError(
                f"Channel index {ch} out of range, current number of channels is {total_channels}"
            )
        resolved.append(idx)
    return resolved


def _zscore_1d(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    std = x.std()
    if std < eps:
        return np.zeros_like(x)
    return (x - x.mean()) / std


def _metrics(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    mse = float(np.mean(np.square(diff)))
    mae = float(np.mean(np.abs(diff)))
    corr = np.corrcoef(a, b)[0, 1] if a.std() > 1e-6 and b.std() > 1e-6 else np.nan
    l2 = float(np.linalg.norm(diff))
    return {"mse": mse, "mae": mae, "corr": corr, "l2": l2}


def _parse_datetime_string(value: str) -> datetime:
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1]
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        pass
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间戳: {value}")


def _infer_freq_kind(freq: str | None) -> str:
    if not freq:
        return "hour"
    freq_low = freq.lower()
    if "min" in freq_low or freq_low in {"t", "m"}:
        return "minute"
    return "hour"


def _datetime_to_mark_tuple(dt: datetime, timeenc: int | None, freq_kind: str, tuple_len: int) -> Tuple[int, ...]:
    if tuple_len <= 0:
        raise ValueError("time_pairs 长度为 0，无法匹配时间戳")
    if timeenc not in (0, 2):
        raise ValueError("history_start_time 仅支持 timeenc=0 或 2（请使用 --embed raw/stamp）")
    if timeenc == 2:
        comps: List[int] = [dt.year, dt.month, dt.day, dt.hour]
        if tuple_len > 4:
            comps.append(dt.minute)
    else:
        comps = [dt.month, dt.day, dt.weekday(), dt.hour]
        if tuple_len > 4:
            if freq_kind == "minute":
                comps.append(dt.minute // 15)
            else:
                comps.append(dt.minute)
    if len(comps) < tuple_len:
        comps.extend([0] * (tuple_len - len(comps)))
    return tuple(comps[:tuple_len])


def _coerce_tuple_like(raw_values: Sequence[int | float], template: Tuple | None) -> Tuple:
    if template is None:
        return tuple(raw_values)
    if len(raw_values) < len(template):
        raise ValueError(
            f"提供的时间元组长度 {len(raw_values)} 与缓存长度 {len(template)} 不一致"
        )
    coerced: List = []
    for idx, tmpl in enumerate(template):
        target_type = type(tmpl)
        try:
            coerced.append(target_type(raw_values[idx]))
        except Exception:
            coerced.append(raw_values[idx])
    return tuple(coerced[: len(template)])


def _find_positions_by_time(time_pairs: List[Tuple[Tuple, Tuple]] | None, target: Tuple) -> List[int]:
    if not time_pairs:
        return []
    matches: List[int] = []
    for idx, pair in enumerate(time_pairs):
        start_tuple = pair[0]
        if tuple(start_tuple) == tuple(target):
            matches.append(idx)
    return matches


def build_cli() -> argparse.ArgumentParser:
    parent = build_arg_parser(add_help=False)
    parser = argparse.ArgumentParser(
        description="RetrievalBuilder 可视化与调试工具",
        parents=[parent],
    )
    parser.add_argument(
        "--inspect_split",
        choices=["train", "valid", "test"],
        default="test",
        help="选择需要检查的 split",
    )
    parser.add_argument(
        "--num_samples", type=int, default=8, help="随机抽样的样本数量"
    )
    parser.add_argument(
        "--plot_channels",
        type=int,
        nargs="+",
        default=[-1],
        help="需要绘制的通道索引，-1 表示最后一列 (通常是目标列)",
    )
    parser.add_argument(
        "--neighbor_rank",
        type=int,
        default=0,
        help="查看第几个邻居（0 表示 Top-1）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./logs/retrieval_debug",
        help="输出图片及统计信息的目录",
    )
    parser.add_argument(
        "--normalize_eps", type=float, default=1e-6, help="z-score 的 epsilon"
    )
    parser.add_argument(
        "--retriever_index",
        type=str,
        default="flat",
        help="FAISS 索引类型（目前仅 flat 有效）",
    )
    parser.add_argument(
        "--cache_tag",
        type=str,
        default="",
        help="附加在 cache signature 末尾，避免与训练缓存冲突",
    )
    parser.add_argument(
        "--zscore_metrics",
        action="store_true",
        help="额外计算 z-score 后的 MSE/MAE",
    )
    parser.add_argument(
        "--force_cpu",
        action="store_true",
        help="强制在 CPU 上构建检索索引，避免占用 GPU",
    )
    parser.add_argument(
        "--history_start_time",
        type=str,
        default=None,
        help="以 ISO 格式指定历史序列首个时间步（如 2021-01-01 08:00），仅匹配该时间的样本",
    )
    parser.add_argument(
        "--history_start_tuple",
        type=int,
        nargs="+",
        default=None,
        help="直接指定需匹配的时间特征元组（高级用法，需与缓存 time_pairs 长度一致）",
    )

    return parser


def _select_positions(num: int, total: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = min(num, total)
    return np.sort(rng.choice(total, size=pick, replace=False))


def _ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def prepare_retrieval_builder(args) -> RetrievalBuilder:
    channels = args.channel_limit if args.channel_limit and args.channel_limit > 0 else args.enc_in
    device = torch.device("cpu")
    if not args.force_cpu and getattr(args, "use_gpu", False) and torch.cuda.is_available():
        gpu_id = args.gpu if getattr(args, "gpu", None) is not None else 0
        device = torch.device(f"cuda:{gpu_id}")

    rb_config = {
        "seq_len": int(args.seq_len),
        "pred_len": int(args.pred_len),
        "channels": int(channels),
        "hidden_dim": int(args.seq_len),  # Identity encoder => H == seq_len
        "topk": int(args.topk),
        "kb_stride": int(args.kb_stride),
        "retriever_index_params": {"index": args.retriever_index},
        "normalize_embeddings": bool(args.normalize_embeddings),
        "normalize_eps": float(args.normalize_eps),
        "max_encode_batch": int(args.max_encode_batch),
        "device": device,
        "cache_dir": str(args.retrieval_cache_dir),
        "additional_signature": args.cache_tag,
    }
    identity = IdentityModel(channels=int(channels), seq_len=int(args.seq_len))
    rb = RetrievalBuilder(rb_config, model=identity)

    # 加载数据集（仅需 dataset，不使用 dataloader）
    train_data, _ = data_provider(args, flag="train")
    valid_data, _ = data_provider(args, flag="val")
    test_data, _ = data_provider(args, flag="test")

    rb.build_if_needed(train_data, valid_data, test_data)
    return rb


def _compare_dataset_alignment(dataset, cached_seq: np.ndarray, idx: int) -> float:
    _, seq_x, *_ = dataset[idx]
    seq_x = np.asarray(seq_x, dtype=np.float32)
    if seq_x.shape[-1] > cached_seq.shape[-1]:
        seq_x = seq_x[:, : cached_seq.shape[-1]]
    return float(np.max(np.abs(seq_x - cached_seq)))


def _format_time_tuple(tp: tuple | None) -> str:
    if tp is None:
        return ""
    if len(tp) == 4:
        return f"{tp[0]}-{tp[1]}-{tp[2]} {tp[3]}:00"
    elif len(tp) == 5:
        return f"{tp[0]}-{tp[1]}-{tp[2]} {tp[3]}:{tp[4]}"
    else:
        return str(tp)


def _make_figure(sample_id: int,
                 channel: int,
                 query_hist: np.ndarray,
                 query_fut: np.ndarray,
                 neighbor_hist: np.ndarray,
                 neighbor_fut: np.ndarray,
                 metrics_raw_hist: dict,
                 metrics_raw_fut: dict,
                 metrics_z_hist: dict | None,
                 metrics_z_fut: dict | None,
                 split: str,
                 neighbor_idx: int,
                 time_pair_q: tuple | None,
                 time_pair_n: tuple | None,
                 output_path: str) -> None:
    t_hist = np.arange(len(query_hist))
    t_fut = np.arange(len(query_fut))

    fig, axes = plt.subplots(4, 1, figsize=(12, 16), constrained_layout=True)

    query_hist_label = f"Query Hist ({_format_time_tuple(time_pair_q)})" if time_pair_q else "Query Hist"
    neighbor_hist_label = f"Neighbor Hist ({_format_time_tuple(time_pair_n)})" if time_pair_n else "Neighbor Hist"

    axes[0].plot(t_hist, query_hist, label=query_hist_label, color="#1f77b4", linewidth=2)
    axes[0].plot(t_hist, neighbor_hist, label=neighbor_hist_label, color="#ff7f0e", linestyle="--", linewidth=2)
    axes[0].set_title(f"[{split}] Sample {sample_id} vs Neighbor {neighbor_idx} (Channel {channel}) - History")
    axes[0].set_xlabel("History step")
    axes[0].set_ylabel("Value")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    query_fut_label = f"Query Fut ({_format_time_tuple(time_pair_q)})" if time_pair_q else "Query Fut"
    neighbor_fut_label = f"Neighbor Fut ({_format_time_tuple(time_pair_n)})" if time_pair_n else "Neighbor Fut"

    axes[1].plot(t_fut, query_fut, label=query_fut_label, color="#1f77b4", linewidth=2)
    axes[1].plot(t_fut, neighbor_fut, label=neighbor_fut_label, color="#2ca02c", linestyle="--", linewidth=2)
    axes[1].set_title("Future Sequence Comparison")
    axes[1].set_xlabel("Forecast step")
    axes[1].set_ylabel("Value")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_hist, np.abs(query_hist - neighbor_hist), color="#d62728")
    axes[2].set_title("|Query - Neighbor| (History)")
    axes[2].set_xlabel("History step")
    axes[2].set_ylabel("Abs Error")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t_fut, np.abs(query_fut - neighbor_fut), color="#d62728")
    axes[3].set_title("|Query - Neighbor| (Future)")
    axes[3].set_xlabel("Forecast step")
    axes[3].set_ylabel("Abs Error")
    axes[3].grid(True, alpha=0.3)

    text_lines = [
        f"Hist: MSE={metrics_raw_hist['mse']:.4f}, MAE={metrics_raw_hist['mae']:.4f}, L2={metrics_raw_hist['l2']:.4f}, Corr={metrics_raw_hist['corr']:.3f}",
        f"Fut : MSE={metrics_raw_fut['mse']:.4f}, MAE={metrics_raw_fut['mae']:.4f}, L2={metrics_raw_fut['l2']:.4f}, Corr={metrics_raw_fut['corr']:.3f}",
    ]
    if metrics_z_hist is not None and metrics_z_fut is not None:
        text_lines.append(
            f"Hist(z): MSE={metrics_z_hist['mse']:.4f}, Corr={metrics_z_hist['corr']:.3f} | Fut(z): MSE={metrics_z_fut['mse']:.4f}, Corr={metrics_z_fut['corr']:.3f}"
        )
    if time_pair_q is not None and time_pair_n is not None:
        text_lines.append(
            f"Time Range Query:{time_pair_q} Neighbor:{time_pair_n}"
        )
    axes[3].text(
        0.01,
        -0.3,
        "\n".join(text_lines),
        transform=axes[3].transAxes,
        fontsize=10,
        verticalalignment="top",
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = build_cli()
    args = parser.parse_args()

    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    _ensure_dir(output_dir)

    print("[RetrievalDebug] 构建 / 加载 RetrievalBuilder ...")
    rb = prepare_retrieval_builder(args)
    assert rb.kb_dict is not None and rb.retrieval_dict is not None

    split = args.inspect_split
    split_dataset, _ = data_provider(args, flag="train" if split == "train" else ("val" if split == "valid" else "test"))
    # data_provider 返回 dataset + dataloader，这里只需要 dataset
    dataset = split_dataset

    split_values = rb.kb_dict[split]["values"].cpu().numpy()
    split_futures = rb.kb_dict[split]["futures"].cpu().numpy()
    nn_store = rb.retrieval_dict[split]["nn_time_idx"]

    train_values = rb.kb_dict["train"]["values"].cpu().numpy()
    train_futures = rb.kb_dict["train"]["futures"].cpu().numpy()
    train_time_pairs = rb.kb_dict["train"].get("time_pairs")
    split_time_pairs = rb.kb_dict[split].get("time_pairs")

    total_samples = split_values.shape[0]
    if total_samples != len(dataset):
        print(
            f"[警告] dataset 长度 {len(dataset)} 与 builder 缓存 {total_samples} 不一致，结果可能错位。"
        )

    positions: np.ndarray
    template_time = split_time_pairs[0][0] if split_time_pairs else None
    freq_kind = _infer_freq_kind(getattr(dataset, "freq", getattr(args, "freq", "h")))
    target_tuple = None
    if args.history_start_tuple:
        if template_time is None:
            raise SystemExit("Current split cache missing time_pairs, unable to filter by history_start_tuple.")
        target_tuple = _coerce_tuple_like(tuple(args.history_start_tuple), template_time)
    elif args.history_start_time:
        if template_time is None:
            raise SystemExit("Current split cache missing time_pairs, unable to filter by history_start_time.")
        try:
            dt = _parse_datetime_string(args.history_start_time)
            timeenc_mode = getattr(dataset, "timeenc", None)
            raw_tuple = _datetime_to_mark_tuple(dt, timeenc_mode, freq_kind, len(template_time))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        target_tuple = _coerce_tuple_like(raw_tuple, template_time)

    if target_tuple is not None:
        matches = _find_positions_by_time(split_time_pairs, target_tuple)
        if not matches:
            raise SystemExit(
                f"No samples found in split={split} with history start {target_tuple}, please confirm timestamp matches time encoding."
            )
        limit = args.num_samples if args.num_samples and args.num_samples > 0 else len(matches)
        limit = min(limit, len(matches))
        positions = np.asarray(matches[:limit], dtype=int)
        print(
            f"[Select] Matched {len(matches)} samples based on history_start, visualizing first {len(positions)}."
        )
    else:
        positions = _select_positions(args.num_samples, total_samples, args.seed)

    num_channels_cached = split_values.shape[2]
    channels = _parse_channels(args.plot_channels, num_channels_cached)

    neighbor_rank = max(0, min(int(args.neighbor_rank), nn_store.shape[2] - 1))

    summary_rows = []

    for pos in positions:
        sample_id = int(pos)
        query_hist = split_values[sample_id]
        query_fut = split_futures[sample_id]
        align_err = _compare_dataset_alignment(dataset, query_hist, sample_id)
        if align_err > 1e-4:
            print(
                f"[Warning] Sample {sample_id} builder cache differs from dataset by max {align_err:.6f}, please confirm data preprocessing consistency."
            )

        for ch in channels:
            neighbor_idx = int(nn_store[ch, sample_id, neighbor_rank])
            if neighbor_idx < 0:
                print(
                    f"[INFO] Sample {sample_id} channel {ch} has no neighbor at rank {neighbor_rank}."
                )
                continue
            neighbor_hist = train_values[neighbor_idx, :, ch]
            neighbor_fut = train_futures[neighbor_idx, :, ch]

            q_hist = query_hist[:, ch]
            q_fut = query_fut[:, ch]

            metrics_hist = _metrics(q_hist, neighbor_hist)
            metrics_fut = _metrics(q_fut, neighbor_fut)
            metrics_hist_z = metrics_fut_z = None
            if args.zscore_metrics:
                q_hist_z = _zscore_1d(q_hist, args.normalize_eps)
                n_hist_z = _zscore_1d(neighbor_hist, args.normalize_eps)
                q_fut_z = _zscore_1d(q_fut, args.normalize_eps)
                n_fut_z = _zscore_1d(neighbor_fut, args.normalize_eps)
                metrics_hist_z = _metrics(q_hist_z, n_hist_z)
                metrics_fut_z = _metrics(q_fut_z, n_fut_z)

            tp_q = split_time_pairs[sample_id] if split_time_pairs else None
            tp_n = train_time_pairs[neighbor_idx] if train_time_pairs else None

            fname = output_dir / f"split-{split}_sample-{sample_id}_ch-{ch}_nbr-{neighbor_idx}.png"
            _make_figure(
                sample_id=sample_id,
                channel=ch,
                query_hist=q_hist,
                query_fut=q_fut,
                neighbor_hist=neighbor_hist,
                neighbor_fut=neighbor_fut,
                metrics_raw_hist=metrics_hist,
                metrics_raw_fut=metrics_fut,
                metrics_z_hist=metrics_hist_z,
                metrics_z_fut=metrics_fut_z,
                split=split,
                neighbor_idx=neighbor_idx,
                time_pair_q=tp_q,
                time_pair_n=tp_n,
                output_path=str(fname),
            )
            summary_rows.append(
                {
                    "split": split,
                    "sample": sample_id,
                    "channel": ch,
                    "neighbor": neighbor_idx,
                    "hist_mse": metrics_hist["mse"],
                    "hist_corr": metrics_hist["corr"],
                    "fut_mse": metrics_fut["mse"],
                    "fut_corr": metrics_fut["corr"],
                }
            )
            print(
                f"[Saved] {fname.name} | Hist MSE={metrics_hist['mse']:.4f}, Corr={metrics_hist['corr']:.3f}; Fut MSE={metrics_fut['mse']:.4f}, Corr={metrics_fut['corr']:.3f}"
            )

    if summary_rows:
        summary_path = output_dir / "summary_metrics.csv"
        with open(summary_path, "w", encoding="utf-8") as fp:
            fp.write("split,sample,channel,neighbor,hist_mse,hist_corr,fut_mse,fut_corr\n")
            for row in summary_rows:
                fp.write(
                    f"{row['split']},{row['sample']},{row['channel']},{row['neighbor']},{row['hist_mse']:.6f},{row['hist_corr']:.4f},{row['fut_mse']:.6f},{row['fut_corr']:.4f}\n"
                )
        print(f"[Summary] Written to {summary_path}")
    else:
        print("[Summary] No visualizations generated (possibly no available neighbors).")


if __name__ == "__main__":
    main()
