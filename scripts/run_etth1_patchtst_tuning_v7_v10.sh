#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangjing/RAFLib"
cd "$ROOT"

CONFIGS=(
  "configs/etth1_patchtst_tuning/v7_soft8_nf_lr2e4_cos30.yaml"
  "configs/etth1_patchtst_tuning/v8_soft16_nf_lr2e4_cos30.yaml"
  "configs/etth1_patchtst_tuning/v9_soft32_nf_lr2e4_cos30.yaml"
  "configs/etth1_patchtst_tuning/v10_soft64_nf_lr1e4_cos30.yaml"
)

echo "[START] $(date '+%F %T %Z') ETTh1+PatchTST tuning v7-v10"
python3 -V

for cfg in "${CONFIGS[@]}"; do
  echo "============================================================"
  echo "[RUN] $(date '+%F %T %Z') $cfg"
  python3 run.py --config "$cfg"
  echo "[DONE] $(date '+%F %T %Z') $cfg"
  echo "============================================================"
done

echo "[ALL_DONE] $(date '+%F %T %Z') ETTh1+PatchTST tuning v7-v10"
