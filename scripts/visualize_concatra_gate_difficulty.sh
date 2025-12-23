#!/usr/bin/env bash
# Batch visualization for ConcatRA hard-gate experiments
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${REPO_ROOT}/logs/ConcatRA_HardGate_weather"
VIS_SCRIPT="${REPO_ROOT}/tools/visualize_gate_difficulty.py"

USE_GPU="${USE_GPU:-0}"
SAMPLE_LIMIT="${SAMPLE_LIMIT:--1}"
FIGURE_DPI="${FIGURE_DPI:-200}"

if [[ ! -d "${LOG_ROOT}" ]]; then
  echo "Log directory not found: ${LOG_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${VIS_SCRIPT}" ]]; then
  echo "Visualization script not found: ${VIS_SCRIPT}" >&2
  exit 1
fi

for exp_dir in "${LOG_ROOT}"/*/; do
  [[ -d "${exp_dir}" ]] || continue
  ckpt="${exp_dir%/}/checkpoints/checkpoint.pth"
  if [[ ! -f "${ckpt}" ]]; then
    echo "Skipping $(basename "${exp_dir}"): checkpoint.pth not found" >&2
    continue
  fi

  output_dir="${exp_dir%/}/analysis/gate_difficulty"
  mkdir -p "${output_dir}"

  echo "[GateViz] Processing $(basename "${exp_dir}")"
  python "${VIS_SCRIPT}" \
    --eval_checkpoint "${ckpt}" \
    --use_gpu "${USE_GPU}" \
    --output_path "${output_dir}/gate_vs_difficulty.png" \
    --export_csv "${output_dir}/gate_vs_difficulty.csv" \
    --sample_limit "${SAMPLE_LIMIT}" \
    --figure_dpi "${FIGURE_DPI}" \
    --data "custom" 
done
