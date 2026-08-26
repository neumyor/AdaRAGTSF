#!/usr/bin/env python3
"""Generate the self-contained Chinese figures for this report."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "figure_metrics.csv"
SAMPLE_PATH = ROOT / "data" / "selected_sample_evidence.npz"
FIGURE_DIR = ROOT / "figures"

BLUE = "#3972B8"
ORANGE = "#E88C30"
GREEN = "#2B9A66"
RED = "#D75252"
GRAY = "#6B7280"
LIGHT_GRAY = "#E5E7EB"


def configure_chinese_font() -> tuple[str, str]:
    """Select an installed CJK font and disable Unicode-minus issues."""
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Droid Sans Fallback",
        "AR PL UKai CN",
    ]
    for family in candidates:
        try:
            font_path = font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": [family],
                "axes.unicode_minus": False,
                "figure.facecolor": "white",
                "axes.facecolor": "white",
                "savefig.facecolor": "white",
                "font.size": 11,
                "axes.titlesize": 14,
                "axes.labelsize": 11,
                "legend.fontsize": 10,
            }
        )
        return family, font_path
    raise RuntimeError("没有找到可用于 Matplotlib 的中文字体。")


def load_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_value = row["value"].strip()
            rows.append(
                {
                    **row,
                    "figure": int(row["figure"]),
                    "value": float(raw_value) if raw_value else math.nan,
                }
            )
    return rows


def load_sample_evidence() -> dict[str, np.ndarray]:
    with np.load(SAMPLE_PATH, allow_pickle=False) as bundle:
        return {key: np.asarray(bundle[key]) for key in bundle.files}


def value(rows: list[dict[str, object]], figure: int, combo: str, series: str) -> float:
    matches = [
        float(row["value"])
        for row in rows
        if row["figure"] == figure
        and row["combination"] == combo
        and row["series"] == series
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected one metric: figure={figure}, combo={combo}, series={series}")
    return matches[0]


def style_axis(ax: plt.Axes, *, zero_line: bool = False) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CA3AF")
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color="#374151", linewidth=1.0, zorder=2)


def label_bars(ax: plt.Axes, bars, *, fmt: str, offset: float = 3) -> None:
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset if height >= 0 else -offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
            color="#111827",
        )


def save(fig: plt.Figure, filename: str, title: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURE_DIR / filename,
        dpi=200,
        bbox_inches="tight",
        metadata={"Title": title, "Software": "Matplotlib"},
    )
    plt.close(fig)


def figure_1(rows: list[dict[str, object]]) -> None:
    combos = ["ETTh1 × TSMixer", "ETTh2 × TSMixer", "ETTh2 × SegRNN"]
    x = np.arange(len(combos))
    width = 0.34

    generic_affinity = [value(rows, 1, c, "Generic-RAG 目标亲和度") for c in combos]
    targeted_affinity = [value(rows, 1, c, "Targeted-RAG 目标亲和度") for c in combos]
    generic_coverage = [
        value(rows, 1, c, "Generic-RAG confirmation 覆盖改善") for c in combos
    ]
    targeted_coverage = [
        value(rows, 1, c, "Targeted-RAG confirmation 覆盖改善") for c in combos
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7), constrained_layout=True)
    fig.suptitle("图 1　定向合成完成了训练内目标，但没有补到后续真正需要的转移", fontsize=16, weight="bold")

    ax = axes[0]
    b1 = ax.bar(x - width / 2, generic_affinity, width, label="Generic-RAG", color=GRAY, zorder=3)
    b2 = ax.bar(x + width / 2, targeted_affinity, width, label="Targeted-RAG", color=BLUE, zorder=3)
    label_bars(ax, b1, fmt="{:.3f}")
    label_bars(ax, b2, fmt="{:.3f}")
    ax.set_title("训练表征空间：目标区域亲和度")
    ax.set_ylabel("亲和度分数（越高越接近预定区域）")
    ax.set_xticks(x, [c.replace(" × ", "\n") for c in combos])
    ax.set_ylim(0, 0.55)
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax)

    ax = axes[1]
    b1 = ax.bar(x - width / 2, generic_coverage, width, label="Generic-RAG", color=GRAY, zorder=3)
    b2 = ax.bar(x + width / 2, targeted_coverage, width, label="Targeted-RAG", color=ORANGE, zorder=3)
    label_bars(ax, b1, fmt="{:+.2f}%")
    label_bars(ax, b2, fmt="{:+.2f}%")
    ax.set_title("更晚 confirmation：真实转移覆盖变化")
    ax.set_ylabel("相对 Base 的覆盖改善（%）")
    ax.set_xticks(x, [c.replace(" × ", "\n") for c in combos])
    ax.set_ylim(-7.2, 5.7)
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax, zero_line=True)

    fig.text(
        0.5,
        -0.02,
        "左图说明生成器执行正确；右图说明“训练中更稀有”并不等于“后续验证时段真正需要”。",
        ha="center",
        fontsize=11,
        color="#374151",
    )
    save(fig, "01_targeted_synthesis_mismatch.png", "定向合成与后续需求错配")


def figure_2(rows: list[dict[str, object]]) -> None:
    combos = [
        "ETTh1 开发 × TSMixer",
        "ETTm2 冻结 × TSMixer",
        "ETTm2 冻结 × SegRNN",
    ]
    short = ["ETTh1 开发\nTSMixer", "ETTm2 冻结\nTSMixer", "ETTm2 冻结\nSegRNN"]
    colors = [GRAY, BLUE, GREEN]
    x = np.arange(len(combos))

    internal = [value(rows, 2, c, "训练内部 query 覆盖改善") for c in combos]
    confirmation = [value(rows, 2, c, "confirmation 覆盖改善") for c in combos]
    downstream = [value(rows, 2, c, "下游目标区 MAE 改善") for c in combos]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    fig.suptitle("图 2　开发阶段通过不等于冻结迁移通过", fontsize=16, weight="bold")

    panels = [
        (internal, "训练内部 query 覆盖", "相对 Latent-RAG 改善（%）", (0, 18)),
        (confirmation, "更晚 confirmation 覆盖", "相对 Base 改善（%）", (-0.5, 1.55)),
        (downstream, "增强训练后的目标区 MAE", "相对 Base 改善（%）", (-0.04, 0.42)),
    ]
    for ax, (vals, title, ylabel, ylim) in zip(axes, panels):
        bars = ax.bar(x, vals, width=0.62, color=colors, zorder=3)
        label_bars(ax, bars, fmt="{:+.3f}%")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, short)
        ax.set_ylim(*ylim)
        style_axis(ax, zero_line=ylim[0] < 0)

    axes[2].axhline(0.2, color=RED, linestyle="--", linewidth=1.2, label="预注册最低改善 0.20%")
    axes[2].annotate(
        "覆盖门失败\n按协议未训练",
        xy=(1, 0.02),
        ha="center",
        va="bottom",
        fontsize=9,
        color=RED,
    )
    axes[2].legend(frameon=False, loc="upper right")

    fig.text(
        0.5,
        -0.03,
        "三个组合在训练内部都能改善 query 覆盖；到真正后续时段后，一个转负、一个收益过小，冻结项目门为 0/2。",
        ha="center",
        fontsize=11,
        color="#374151",
    )
    save(fig, "02_development_to_frozen_validation.png", "开发通过但冻结验证失败")


def figure_3(rows: list[dict[str, object]]) -> None:
    combos = [
        "ETTh1 confirmation × TSMixer",
        "ETTm2 冻结 × TSMixer",
        "ETTm2 冻结 × SegRNN",
    ]
    short = ["ETTh1 confirmation\nTSMixer", "ETTm2 冻结\nTSMixer", "ETTm2 冻结\nSegRNN"]
    methods = ["Latent-RAG", "Time-RAG", "Consensus-RAG"]
    series_names = {
        "Latent-RAG": ("Latent-RAG 目标区 MAE 改善", "Latent-RAG overall MAE 改善"),
        "Time-RAG": ("Time-RAG 目标区 MAE 改善", "Time-RAG overall MAE 改善"),
        "Consensus-RAG": ("Consensus-RAG 目标区 MAE 改善", "Consensus-RAG overall MAE 改善"),
    }
    method_colors = [GRAY, BLUE, ORANGE]
    x = np.arange(len(combos))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), constrained_layout=True)
    fig.suptitle("图 3　推理期动态检索在冻结 ETTm2 两模型上有效", fontsize=16, weight="bold")

    for ax, metric_index, title, ylabel, ylim in [
        (axes[0], 0, "高风险目标区", "MAE 相对 Base 改善（%）", (0, 4.9)),
        (axes[1], 1, "全部样本", "MAE 相对 Base 改善（%）", (0, 1.12)),
    ]:
        for i, (method, color) in enumerate(zip(methods, method_colors)):
            vals = [value(rows, 3, c, series_names[method][metric_index]) for c in combos]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=method, color=color, zorder=3)
            label_bars(ax, bars, fmt="{:.2f}%", offset=2)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, short)
        ax.set_ylim(*ylim)
        style_axis(ax)

    axes[0].legend(frameon=False, loc="upper left")
    axes[1].legend(frameon=False, loc="upper left")
    fig.text(
        0.5,
        -0.025,
        "三种 query 条件检索都优于 Base。Time-RAG 在两个冻结 ETTm2 组合中最好，但在 ETTh1 confirmation 中不是最好。",
        ha="center",
        fontsize=11,
        color="#374151",
    )
    save(fig, "03_inference_time_frozen_results.png", "推理期动态 RAG 冻结结果")


def figure_4(samples: dict[str, np.ndarray]) -> None:
    labels = [str(item).replace(" × ", "\n") for item in samples["combination_labels"]]
    winners = samples["winner_fraction"] * 100.0
    positive = samples["time_positive_fraction"] * 100.0
    x = np.arange(len(labels))
    method_names = ["Latent-RAG", "Time-RAG", "Consensus-RAG"]
    colors = [GRAY, BLUE, ORANGE]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    fig.suptitle("图 4　具体案例在全部高风险 confirmation 样本中的位置", fontsize=16, weight="bold")

    bottom = np.zeros(len(labels), dtype=np.float32)
    for method, color, values in zip(method_names, colors, winners.T):
        bars = axes[0].bar(x, values, bottom=bottom, width=0.62, label=method, color=color, zorder=3)
        for bar, part, start in zip(bars, values, bottom):
            if part >= 9:
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    start + part / 2,
                    f"{part:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white",
                    weight="bold",
                )
        bottom += values
    axes[0].set_title("每个样本中误差最低的检索方法")
    axes[0].set_ylabel("占高风险 confirmation 样本比例（%）")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False, loc="upper center", ncol=3)
    style_axis(axes[0])

    distributions = [samples[f"time_gain_{i}"] for i in range(3)]
    boxes = axes[1].boxplot(
        distributions,
        positions=x,
        widths=0.55,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.5},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
    )
    for box in boxes["boxes"]:
        box.set_facecolor(BLUE)
        box.set_alpha(0.82)
    axes[1].axhline(0, color="#374151", linewidth=1.0)
    axes[1].set_title("Time-RAG 的逐样本 MAE 改善分布（5%–95%）")
    axes[1].set_ylabel("相对 Base 改善（%）")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(-12, 13)
    style_axis(axes[1])
    for position, rate in enumerate(positive):
        axes[1].text(position, 11.7, f"改善比例 {rate:.1f}%", ha="center", fontsize=9)

    combo_positions = {"ETTh1×TSMixer": 0, "ETTm2×TSMixer": 1, "ETTm2×SegRNN": 2}
    jitters = {"A": -0.09, "B": 0.0, "C": 0.0, "D": 0.09}
    for case_index, code in enumerate(samples["case_codes"]):
        key = f"{samples['datasets'][case_index]}×{samples['models'][case_index]}"
        position = combo_positions[key] + jitters[str(code)]
        gain = float(samples["method_gain_pct"][case_index, 1])
        axes[1].scatter(position, gain, s=58, color=RED, edgecolor="white", linewidth=0.8, zorder=5)
        axes[1].annotate(
            str(code),
            (position, gain),
            xytext=(4, 5 if gain >= 0 else -13),
            textcoords="offset points",
            fontsize=10,
            weight="bold",
            color=RED,
        )

    fig.text(
        0.5,
        -0.02,
        "A/B 是各自 Time-RAG 胜出子集的中位样本；C 是 Latent-RAG 胜出子集的中位样本；D 是 Time-RAG 退化子集的中位样本。",
        ha="center",
        fontsize=10.5,
        color="#374151",
    )
    save(fig, "04_sample_selection_context.png", "具体样本的总体分布位置")


def sample_figure(
    samples: dict[str, np.ndarray], case_index: int, figure_number: int, filename: str
) -> None:
    code = str(samples["case_codes"][case_index])
    dataset = str(samples["datasets"][case_index])
    model = str(samples["models"][case_index])
    timestamp = str(samples["forecast_starts"][case_index]).replace("T", " ")
    channel_names = [str(item) for item in samples["channel_names"]]
    step = float(samples["step_hours"][case_index])
    history_x = np.arange(-samples["histories_raw"].shape[1], 0) * step
    future_x = np.arange(samples["targets_raw"].shape[1]) * step

    history = samples["histories_raw"][case_index]
    target_raw = samples["targets_raw"][case_index]
    raw_methods = [
        samples["bases_raw"][case_index],
        samples["latent_raw"][case_index],
        samples["time_raw"][case_index],
        samples["consensus_raw"][case_index],
    ]
    standardized_target = samples["targets_standardized"][case_index]
    standardized_methods = [
        samples["bases_standardized"][case_index],
        samples["latent_standardized"][case_index],
        samples["time_standardized"][case_index],
        samples["consensus_standardized"][case_index],
    ]
    names = ["Base", "Latent-RAG", "Time-RAG", "Consensus-RAG"]
    colors = [RED, GREEN, BLUE, ORANGE]
    styles = ["--", "-.", "-", ":"]
    widths = [1.5, 1.25, 1.8, 1.4]

    fig, axes = plt.subplots(4, 2, figsize=(14.5, 12.2), constrained_layout=True)
    axes_flat = axes.ravel()
    gains = samples["method_gain_pct"][case_index]
    fig.suptitle(
        f"图 {figure_number}　案例 {code}：{dataset} × {model}，预测起点 {timestamp}\n"
        f"风险 {samples['risk'][case_index]:.3f}；逐样本 MAE 改善：Latent {gains[0]:+.2f}% / Time {gains[1]:+.2f}% / Consensus {gains[2]:+.2f}%",
        fontsize=15,
        weight="bold",
    )

    for channel, ax in enumerate(axes_flat[:7]):
        ax.axvspan(0, future_x[-1] + step, color="#F3F4F6", alpha=0.8, zorder=0)
        ax.plot(history_x, history[:, channel], color="#374151", linewidth=1.35, zorder=3)
        ax.plot(future_x, target_raw[:, channel], color="#111827", linewidth=2.2, zorder=5)
        for prediction, name, color, style, width in zip(raw_methods, names, colors, styles, widths):
            ax.plot(
                future_x,
                prediction[:, channel],
                label=name,
                color=color,
                linestyle=style,
                linewidth=width,
                alpha=0.95,
                zorder=4,
            )
        ax.axvline(0, color="#6B7280", linewidth=0.9)
        ax.set_title(channel_names[channel])
        ax.set_ylabel("原始量纲")
        ax.set_xlim(history_x[0], future_x[-1] + step)
        style_axis(ax)
        if channel < 5:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("相对预测起点的时间（小时）")

    error_axis = axes_flat[7]
    horizon = np.arange(1, standardized_target.shape[0] + 1)
    for prediction, name, color, style, width in zip(
        standardized_methods, names, colors, styles, widths
    ):
        error = np.mean(np.abs(prediction - standardized_target), axis=1)
        error_axis.plot(
            horizon,
            error,
            label=name,
            color=color,
            linestyle=style,
            linewidth=width,
        )
    error_axis.set_title("每个预测步的 7 通道平均绝对误差")
    error_axis.set_xlabel("预测步")
    error_axis.set_ylabel("标准化空间 MAE")
    error_axis.set_xlim(1, standardized_target.shape[0])
    style_axis(error_axis)

    legend_handles = [
        Line2D([0], [0], color="#374151", linewidth=1.35, label="已观测历史"),
        Line2D([0], [0], color="#111827", linewidth=2.2, label="真实未来"),
        *[
            Line2D([0], [0], color=color, linestyle=style, linewidth=width, label=name)
            for name, color, style, width in zip(names, colors, styles, widths)
        ],
    ]
    axes_flat[0].legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.82,
        fontsize=7.5,
    )
    save(fig, filename, f"具体样本 {code}：{dataset} × {model}")


def main() -> None:
    family, path = configure_chinese_font()
    rows = load_rows()
    samples = load_sample_evidence()
    figure_1(rows)
    figure_2(rows)
    figure_3(rows)
    figure_4(samples)
    sample_figure(samples, 0, 5, "05_sample_a_ettm2_tsmixer_time_win.png")
    sample_figure(samples, 1, 6, "06_sample_b_ettm2_segrnn_time_win.png")
    sample_figure(samples, 2, 7, "07_sample_c_etth1_latent_win.png")
    sample_figure(samples, 3, 8, "08_sample_d_ettm2_tsmixer_time_harm.png")
    print(f"中文字体: {family} ({path})")
    print(f"图表目录: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
