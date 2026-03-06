#!/usr/bin/env bash
# Generate MC variance difficulty files for every PatchTST experiment under logs/PatchTST.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-logs/PatchTST}
OUTPUT_ROOT=${OUTPUT_ROOT:-logs/mc_difficulty/PatchTST}
SAMPLES=${SAMPLES:-20}
DEVICE="cuda:0"
CKPT_FILENAME=${CKPT_FILENAME:-checkpoint.pth}
SPLIT=${SPLIT:-test}
BATCH_LIMIT=${BATCH_LIMIT:-}

if [[ ! -d "$EXPERIMENT_ROOT" ]]; then
  echo "[error] Experiment root not found: $EXPERIMENT_ROOT" >&2
  exit 1
fi

declare -A DATASET_LABELS=(
  [electricity]=electricity
  [ettm1]=ETTm1
  [traffic]=traffic
  [weather]=weather
)

extra_args=()
if [[ -n "$BATCH_LIMIT" ]]; then
  extra_args+=(--batch_limit "$BATCH_LIMIT")
fi

shopt -s nullglob
for dataset_dir in "$EXPERIMENT_ROOT"/*/; do
  [[ -d "$dataset_dir" ]] || continue
  dataset_key="$(basename "$dataset_dir")"
  dataset_label="${DATASET_LABELS[$dataset_key]:-$dataset_key}"

  exp_dirs=("$dataset_dir"*/)
  if [[ ${#exp_dirs[@]} -eq 0 ]]; then
    echo "[warn] No experiment directories under $dataset_dir" >&2
    continue
  fi

  for exp_dir in "${exp_dirs[@]}"; do
    exp_dir="${exp_dir%/}"
    echo "[info] Processing $exp_dir (dataset=$dataset_label)"
    python tools/generate_mc_difficulty.py \
      --experiment_path "$exp_dir" \
      --dataset "$dataset_label" \
      --split "$SPLIT" \
      --samples "$SAMPLES" \
      --device "$DEVICE" \
      --ckpt_filename "$CKPT_FILENAME" \
      --output_dir "$OUTPUT_ROOT/$dataset_key" \
      "${extra_args[@]}"
  done
done
shopt -u nullglob
