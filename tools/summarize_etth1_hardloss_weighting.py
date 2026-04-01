#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_MD = ROOT / "logs/hard_sample_analysis/etth1_patchtst_hardloss_weighting_summary.md"

runs = {
    "v10": {
        "name": "v10_soft64_nf_lr1e4_cos30 (baseline)",
        "metrics": ROOT / "logs/long_term_forecast_concatretrievalra_patchtst_etth1_192_96_v10_soft64_nf_lr1e4_ConcatRetrievalRA_ETTh1_tune_v10_softgate_h64_nofuture_lr1e4_cos30_ftM_sl192_ll96_pl96_0/results/test_metrics.npy",
        "analysis": None,
    },
    "v15": {
        "name": "v15_soft64_nf_lr1e4_cos30_hardw_linear_a0.5",
        "metrics": ROOT / "logs/long_term_forecast_concatretrievalra_patchtst_etth1_192_96_v15_soft64_nf_lr1e4_cos30_hardw_linear_a0p5_ConcatRetrievalRA_ETTh1_tune_v15_soft64_nf_lr1e4_cos30_hardw_linear_a0p5_ftM_sl192_ll96_pl96_0/results/test_metrics.npy",
        "analysis": ROOT / "logs/hard_sample_analysis/etth1_v10_vs_v15_top10_50.json",
    },
    "v16": {
        "name": "v16_soft64_nf_lr1e4_cos30_hardw_linear_a1.0",
        "metrics": ROOT / "logs/long_term_forecast_concatretrievalra_patchtst_etth1_192_96_v16_soft64_nf_lr1e4_cos30_hardw_linear_a1p0_ConcatRetrievalRA_ETTh1_tune_v16_soft64_nf_lr1e4_cos30_hardw_linear_a1p0_ftM_sl192_ll96_pl96_0/results/test_metrics.npy",
        "analysis": ROOT / "logs/hard_sample_analysis/etth1_v10_vs_v16_top10_50.json",
    },
    "v17": {
        "name": "v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.5_lo1.0",
        "metrics": ROOT / "logs/long_term_forecast_concatretrievalra_patchtst_etth1_192_96_v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0p3_hi1p5_lo1p0_ConcatRetrievalRA_ETTh1_tune_v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0p3_hi1p5_lo1p0_ftM_sl192_ll96_pl96_0/results/test_metrics.npy",
        "analysis": ROOT / "logs/hard_sample_analysis/etth1_v10_vs_v17_top10_50.json",
    },
}

base = np.load(runs["v10"]["metrics"])
base_mae, base_mse = float(base[0]), float(base[1])

lines = []
lines.append("# ETTh1 PatchTST Hard-sample Loss Weighting Summary (v10 vs v15/v16/v17)\n")
lines.append(f"Baseline (v10) Test MAE/MSE: **{base_mae:.6f} / {base_mse:.6f}**\n")
lines.append("## Overall Test Metrics vs v10\n")
lines.append("| Run | Test MAE | Test MSE | ΔMAE (run-v10) | ΔMSE (run-v10) | Overall MAE Improve% vs v10 | Overall MSE Improve% vs v10 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")

summary = {}
for key, cfg in runs.items():
    arr = np.load(cfg["metrics"])
    mae, mse = float(arr[0]), float(arr[1])
    d_mae, d_mse = mae - base_mae, mse - base_mse
    imp_mae = (base_mae - mae) / max(base_mae, 1e-12) * 100.0
    imp_mse = (base_mse - mse) / max(base_mse, 1e-12) * 100.0
    summary[key] = dict(mae=mae, mse=mse, d_mae=d_mae, d_mse=d_mse, imp_mae=imp_mae, imp_mse=imp_mse)
    lines.append(f"| {cfg['name']} | {mae:.6f} | {mse:.6f} | {d_mae:+.6f} | {d_mse:+.6f} | {imp_mae:+.3f}% | {imp_mse:+.3f}% |")

for key in ["v15", "v16", "v17"]:
    cfg = runs[key]
    analysis = json.loads(Path(cfg["analysis"]).read_text(encoding="utf-8"))
    rows = analysis["topk_percent_results"]
    hardavg_mae_improve = float(np.mean([r["mae_improvement_pct"] for r in rows]))
    hardavg_mse_improve = float(np.mean([r["mse_improvement_pct"] for r in rows]))

    lines.append(f"\n## {cfg['name']} : Top10~50 Hard Subset (vs v10)\n")
    lines.append("| TopK Hard % | MAE Improve% | MSE Improve% |")
    lines.append("|---:|---:|---:|")
    for r in rows:
        lines.append(f"| {int(r['top_percent'])}% | {r['mae_improvement_pct']:+.3f}% | {r['mse_improvement_pct']:+.3f}% |")
    lines.append(f"| HardAvg(10~50) | {hardavg_mae_improve:+.3f}% | {hardavg_mse_improve:+.3f}% |")

lines.append("\n## Conclusion\n")
lines.append("- hard MSE 是否转正（相对 v10）: **否**。v15/v16/v17 在 top10~50 的 MSE Improve% 全部为负。")
best = max(["v15", "v16", "v17"], key=lambda k: np.mean([r["mse_improvement_pct"] for r in json.loads(Path(runs[k]["analysis"]).read_text(encoding="utf-8"))["topk_percent_results"]]))
best_rows = json.loads(Path(runs[best]["analysis"]).read_text(encoding="utf-8"))["topk_percent_results"]
best_hardavg = float(np.mean([r["mse_improvement_pct"] for r in best_rows]))
lines.append(f"- 最接近转正方案: **{runs[best]['name']}**，HardAvg MSE Improve = **{best_hardavg:+.3f}%**（仍为负）。")
lines.append("- 下一步建议: 先保持 gate 结构不变，仅尝试更温和重加权（如 linear alpha=0.1/0.2/0.3，或 threshold hi<=1.2 且 low<1.0 做 easy-downweight），并加入 warmup（前5~10 epoch 关闭 weighting）以降低早期训练偏置。")

OUT_MD.parent.mkdir(parents=True, exist_ok=True)
OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUT_MD)
