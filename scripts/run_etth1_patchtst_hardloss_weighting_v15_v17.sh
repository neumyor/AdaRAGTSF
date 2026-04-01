#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangjing/RAFLib"
cd "$ROOT"

CONFIGS=(
  "configs/etth1_patchtst_tuning/v15_soft64_nf_lr1e4_cos30_hardw_linear_a0.5.yaml"
  "configs/etth1_patchtst_tuning/v16_soft64_nf_lr1e4_cos30_hardw_linear_a1.0.yaml"
  "configs/etth1_patchtst_tuning/v17_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.5_lo1.0.yaml"
)

echo "[START] $(date '+%F %T %Z') ETTh1 PatchTST hard-loss weighting v15-v17"
for cfg in "${CONFIGS[@]}"; do
  echo "============================================================"
  echo "[RUN]  $(date '+%F %T %Z') $cfg"
  python3 run.py --config "$cfg"
  echo "[DONE] $(date '+%F %T %Z') $cfg"
  echo "============================================================"
done

echo "[ALL_DONE] $(date '+%F %T %Z')"
