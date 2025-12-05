#!/bin/bash
# Iterate over different kb_stride values for inspect_retrieval_builder.py
# and store visualization outputs in separate folders.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "${SCRIPT_DIR}/.." && pwd)
PYTHON=${PYTHON:-python}

# -------- User-adjustable section --------
DATA_ROOT="${PROJECT_ROOT}/data/traffic"
RESULT_ROOT="${PROJECT_ROOT}/test_results"
KB_STRIDES=(2 4 8 12)
NUM_SAMPLES=5
CHANNEL_LIMIT=1
PLOT_CHANNELS=(0)
SEED=2024
# ----------------------------------------

COMMON_ARGS=(
  --task_name long_term_forecast
  --model_id debug_retrieval
  --des traffic_debug
  --data custom
  --root_path "${DATA_ROOT}/"
  --data_path traffic.csv
  --features M
  --target OT
  --seq_len 192
  --label_len 48
  --pred_len 96
  --enc_in 1
  --dec_in 1
  --c_out 1
  --channel_limit ${CHANNEL_LIMIT}
  --topk 1
  --retrieval_cache_dir "${PROJECT_ROOT}/cache/retrieval"
  --inspect_split test
  --num_samples ${NUM_SAMPLES}
  --neighbor_rank 0
  --zscore_metrics
  --seed ${SEED}
)

for KB in "${KB_STRIDES[@]}"; do
  echo "[Inspect] Running kb_stride=${KB}"
  OUTPUT_DIR="${RESULT_ROOT}/retrieval_debug_traffic_kb${KB}"
  mkdir -p "${OUTPUT_DIR}"

  ${PYTHON} "${PROJECT_ROOT}/tools/inspect_retrieval_builder.py" \
    "${COMMON_ARGS[@]}" \
    --kb_stride "${KB}" \
    --plot_channels "${PLOT_CHANNELS[@]}" \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
done
