#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangjing/RAFLib"
cd "$ROOT"

CONFIGS=(
  "configs/etth1_patchtst_tuning/v1_hardgate_t032_low015.yaml"
  "configs/etth1_patchtst_tuning/v2_hardgate_t030_low015.yaml"
  "configs/etth1_patchtst_tuning/v3_softgate_h16.yaml"
  "configs/etth1_patchtst_tuning/v4_softgate_h16_nofuture.yaml"
  "configs/etth1_patchtst_tuning/v5_hardgate_t032_low015_lr3e4_cos20.yaml"
  "configs/etth1_patchtst_tuning/v6_softgate_h16_nofuture_lr3e4_cos20.yaml"
)

echo "[START] $(date '+%F %T %Z') ETTh1+PatchTST tuning x6"
python3 -V

for cfg in "${CONFIGS[@]}"; do
  echo "============================================================"
  echo "[RUN] $(date '+%F %T %Z') $cfg"
  python3 run.py --config "$cfg"
  echo "[DONE] $(date '+%F %T %Z') $cfg"
  echo "============================================================"
done

echo "[ALL_DONE] $(date '+%F %T %Z') ETTh1+PatchTST tuning x6"
