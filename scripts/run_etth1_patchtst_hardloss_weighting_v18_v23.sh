#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangjing/RAFLib"
cd "$ROOT"

mkdir -p logs/runner

CONFIGS=(
  "configs/etth1_patchtst_tuning/v18_soft64_nf_lr1e4_cos30_hardw_linear_a0.1_warm5.yaml"
  "configs/etth1_patchtst_tuning/v19_soft64_nf_lr1e4_cos30_hardw_linear_a0.2_warm5.yaml"
  "configs/etth1_patchtst_tuning/v20_soft64_nf_lr1e4_cos30_hardw_linear_a0.3_warm5.yaml"
  "configs/etth1_patchtst_tuning/v21_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.1_lo0.95_warm5.yaml"
  "configs/etth1_patchtst_tuning/v22_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.2_lo0.95_warm5.yaml"
  "configs/etth1_patchtst_tuning/v23_soft64_nf_lr1e4_cos30_hardw_threshold_t0.3_hi1.2_lo0.90_warm10.yaml"
)

LOG="logs/runner/etth1_patchtst_hardloss_weighting_v18_v23_$(date '+%Y%m%d_%H%M%S').log"
echo "[START] $(date '+%F %T %Z') ETTh1 PatchTST hard-loss weighting v18-v23" | tee -a "$LOG"

for cfg in "${CONFIGS[@]}"; do
  echo "============================================================" | tee -a "$LOG"
  echo "[RUN]  $(date '+%F %T %Z') $cfg" | tee -a "$LOG"
  python3 run.py --config "$cfg" 2>&1 | tee -a "$LOG"
  echo "[DONE] $(date '+%F %T %Z') $cfg" | tee -a "$LOG"
  echo "============================================================" | tee -a "$LOG"
done

echo "[ALL_DONE] $(date '+%F %T %Z')" | tee -a "$LOG"
echo "$LOG"
