#!/usr/bin/env bash
# Run neighbor-future vs MC-difficulty analysis for every PatchTST experiment.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-logs/PatchTST}
DIFFICULTY_ROOT=${DIFFICULTY_ROOT:-logs/mc_difficulty/PatchTST}
PLOT_ROOT=${PLOT_ROOT:-logs/retrieval_analysis/PatchTST}
CACHE_DIR=${CACHE_DIR:-cache/retrieval}

TOPK=${TOPK:-10}
KB_STRIDE=${KB_STRIDE:-16}
BATCH_SIZE=${BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-4}
MODEL_TYPE=${MODEL_TYPE:-tail_focus}
TAIL_STEPS=${TAIL_STEPS:-64}
SUBSET_STEPS=${SUBSET_STEPS:-}
CHANNEL_IDX=${CHANNEL_IDX:--1}
NEIGHBOR_TOPK=${NEIGHBOR_TOPK:-5}
ERROR_METRIC=${ERROR_METRIC:-mse}
ALIGNMENT_SAMPLES=${ALIGNMENT_SAMPLES:-128}
VIZ_TOP=${VIZ_TOP:-5}
MC_SPLIT=${MC_SPLIT:-test}

if [[ ! -d "$EXPERIMENT_ROOT" ]]; then
  echo "[error] Experiment root not found: $EXPERIMENT_ROOT" >&2
  exit 1
fi

declare -A DATASET_BUILDERS=(
  [electricity]=electricity_top30
  [ettm1]=ettm1
  [traffic]=traffic_top30
  [weather]=weather
)

declare -A DATASET_LABELS=(
  [electricity]=electricity
  [ettm1]=ETTm1
  [traffic]=traffic
  [weather]=weather
)

shopt -s nullglob
for dataset_dir in "$EXPERIMENT_ROOT"/*/; do
  [[ -d "$dataset_dir" ]] || continue
  dataset_key="$(basename "$dataset_dir")"
  dataset_cfg="${DATASET_BUILDERS[$dataset_key]}"
  dataset_label="${DATASET_LABELS[$dataset_key]}"

  if [[ -z "$dataset_cfg" ]] || [[ -z "$dataset_label" ]]; then
    echo "[warn] Skipping unsupported dataset folder: $dataset_key" >&2
    continue
  fi

  difficulty_file="$DIFFICULTY_ROOT/$dataset_key/${dataset_label}_${MC_SPLIT}_mc_variance_channel_difficulty.npz"
  if [[ ! -f "$difficulty_file" ]]; then
    echo "[warn] Missing MC difficulty file for $dataset_key -> $difficulty_file" >&2
    continue
  fi

  exp_dirs=("$dataset_dir"*/)
  if [[ ${#exp_dirs[@]} -eq 0 ]]; then
    echo "[warn] No experiments under $dataset_dir" >&2
    continue
  fi

  for exp_dir in "${exp_dirs[@]}"; do
    exp_dir="${exp_dir%/}"
    exp_name="$(basename "$exp_dir")"
    plot_dir="$PLOT_ROOT/$dataset_key/$exp_name"
    result_dir="$exp_dir"
    if [[ -d "$exp_dir/results" ]]; then
      result_dir="$exp_dir/results"
    fi
    echo "[info] Analyzing $exp_dir (dataset_cfg=$dataset_cfg, mc_label=$dataset_label)"
    python tools/analyze_neighbor_future_error_mc.py \
      --cache-dir "$CACHE_DIR" \
      --topk "$TOPK" \
      --kb-stride "$KB_STRIDE" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --dataset "$dataset_cfg" \
      --model-type "$MODEL_TYPE" \
      --tail-steps "$TAIL_STEPS" \
      --subset-steps "$SUBSET_STEPS" \
      --channel-idx "$CHANNEL_IDX" \
      --neighbor-topk "$NEIGHBOR_TOPK" \
      --error-metric "$ERROR_METRIC" \
      --result-dir "$result_dir" \
      --plot-dir "$plot_dir" \
      --alignment-samples "$ALIGNMENT_SAMPLES" \
      --viz-top "$VIZ_TOP" \
      --mc-difficulty-path "$difficulty_file" \
      --mc-split "$MC_SPLIT" \
      --mc-dataset-label "$dataset_label"
  done

done
shopt -u nullglob
