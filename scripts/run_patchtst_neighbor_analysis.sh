#!/usr/bin/env bash
# Run neighbor-future vs difficulty analysis for every PatchTST experiment.
# Usage:
#   ./scripts/run_patchtst_neighbor_analysis.sh
# Optional environment overrides:
#   PYTHON, LOG_ROOT, CACHE_DIR, TOPK, NEIGHBOR_TOPK, KB_STRIDE,
#   BATCH_SIZE, NUM_WORKERS, MODEL_TYPE, TAIL_STEPS, ERROR_METRIC, VIZ_TOP

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs/PatchTST}"
ANALYZE_SCRIPT="$PROJECT_ROOT/tools/analyze_neighbor_future_error.py"
CACHE_DIR="${CACHE_DIR:-$PROJECT_ROOT/cache/retrieval}"
TOPK="${TOPK:-10}"
NEIGHBOR_TOPK="${NEIGHBOR_TOPK:-5}"
KB_STRIDE="${KB_STRIDE:-16}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MODEL_TYPE="${MODEL_TYPE:-tail_focus}"
TAIL_STEPS="${TAIL_STEPS:-64}"
ERROR_METRIC="${ERROR_METRIC:-mse}"
VIZ_TOP="${VIZ_TOP:-0}"

if [[ ! -d "$LOG_ROOT" ]]; then
  echo "[ERROR] Log root '$LOG_ROOT' not found." >&2
  exit 1
fi

if [[ ! -f "$ANALYZE_SCRIPT" ]]; then
  echo "[ERROR] analyze_neighbor_future_error.py not found at $ANALYZE_SCRIPT" >&2
  exit 1
fi

DATASETS=(weather electricity traffic ettm1)
declare -A DATASET_KEYS=(
  [weather]=weather
  [electricity]=electricity_top30
  [traffic]=traffic_top30
  [ettm1]=ettm1
)

for dataset in "${DATASETS[@]}"; do
  dataset_dir="$LOG_ROOT/$dataset"
  if [[ ! -d "$dataset_dir" ]]; then
    echo "[WARN] Dataset directory missing: $dataset_dir"
    continue
  fi
  echo "[INFO] Processing dataset '$dataset' under $dataset_dir"

  while IFS= read -r -d '' exp_dir; do
    difficulty_dir="$exp_dir/difficulty"
    result_dir="$exp_dir/results"
    if [[ ! -d "$difficulty_dir" ]]; then
      echo "  [SKIP] $exp_dir (missing difficulty directory)"
      continue
    fi
    if [[ ! -d "$result_dir" ]]; then
      echo "  [SKIP] $exp_dir (missing results directory)"
      continue
    fi

    difficulty_file="$(find "$difficulty_dir" -maxdepth 1 -type f -name '*_test_error_channel_difficulty.npz' | head -n 1)"
    if [[ -z "$difficulty_file" ]]; then
      echo "  [SKIP] $exp_dir (no *_test_error_channel_difficulty.npz found)"
      continue
    fi

    plot_dir="$exp_dir/retrieval_analysis"
    mkdir -p "$plot_dir"

    cmd=("$PYTHON_BIN" "$ANALYZE_SCRIPT"
      --dataset "${DATASET_KEYS[$dataset]}"
      --cache-dir "$CACHE_DIR"
      --topk "$TOPK"
      --neighbor-topk "$NEIGHBOR_TOPK"
      --kb-stride "$KB_STRIDE"
      --batch-size "$BATCH_SIZE"
      --num-workers "$NUM_WORKERS"
      --model-type "$MODEL_TYPE"
      --tail-steps "$TAIL_STEPS"
      --error-metric "$ERROR_METRIC"
      --difficulty-path "$difficulty_file"
      --result-dir "$result_dir"
      --plot-dir "$plot_dir"
      --viz-top "$VIZ_TOP"
    )

    echo "  [RUN] ${cmd[*]}"
    "${cmd[@]}"
  done < <(find "$dataset_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
done
