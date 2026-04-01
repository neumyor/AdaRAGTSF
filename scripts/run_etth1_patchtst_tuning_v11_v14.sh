#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangjing/RAFLib"
cd "$ROOT"

CONFIGS=(
  "configs/etth1_patchtst_tuning/v11_soft64_nf_lr8e5_cos40.yaml"
  "configs/etth1_patchtst_tuning/v12_soft64_nf_lr6e5_cos40.yaml"
  "configs/etth1_patchtst_tuning/v13_soft96_nf_lr8e5_cos40.yaml"
  "configs/etth1_patchtst_tuning/v14_soft96_nf_lr6e5_cos40.yaml"
)

echo "[START] $(date '+%F %T %Z') ETTh1+PatchTST tuning v11-v14"
python3 -V

for cfg in "${CONFIGS[@]}"; do
  echo "============================================================"
  echo "[RUN] $(date '+%F %T %Z') $cfg"
  python3 run.py --config "$cfg"
  echo "[DONE] $(date '+%F %T %Z') $cfg"
  echo "============================================================"
done

echo "[ALL_DONE] $(date '+%F %T %Z') ETTh1+PatchTST tuning v11-v14"
