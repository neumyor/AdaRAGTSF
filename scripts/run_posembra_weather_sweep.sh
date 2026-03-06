#!/usr/bin/env bash
set -euo pipefail

# Grid-search PosEmbRA hyper-parameters on the Weather dataset.
# Sweeps over use_topk_mean, normalization strategy, and no_reference_ratio.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "$PROJECT_ROOT"

USE_TOPK_MEAN_VALUES=(1 10)
NORM_STRATEGIES=(hist_norm_align hist_norm_concat hist_raw_fut_match_hist)
NO_REFERENCE_RATIOS=(0.0 0.1 0.2 0.4 0.6)
DEFAULT_TOPK=10
LOG_ROOT="./logs/PosEmbRA_weather_sweep"
mkdir -p "$LOG_ROOT"

BASE_ARGS=(
  --task_name long_term_forecast
  --is_training 1
  --model PosEmbRA
  --data custom
  --root_path ./data/weather/
  --data_path weather.csv
  --features M
  --target OT
  --freq h
  --enc_in 21
  --dec_in 21
  --c_out 21
  --seq_len 512
  --label_len 48
  --pred_len 96
  --kb_stride 16
  --train_epochs 10
  --batch_size 32
  --learning_rate 0.001
  --seg_embed_type learnable
  --retrieval_type tail_focus
  --retrieval_tail_length 32
)

for use_topk_mean in "${USE_TOPK_MEAN_VALUES[@]}"; do
  for norm_strategy in "${NORM_STRATEGIES[@]}"; do
    for no_ref_ratio in "${NO_REFERENCE_RATIOS[@]}"; do
      topk_value=$DEFAULT_TOPK
      if (( use_topk_mean > topk_value )); then
        topk_value=$use_topk_mean
      fi

      ratio_label=${no_ref_ratio//./p}
      exp_name="posembra_weather_topkmean${use_topk_mean}_norm${norm_strategy}_noref${ratio_label}"
      echo "[Run] ${exp_name}"

      python run.py "${BASE_ARGS[@]}" \
        --topk "$topk_value" \
        --use_topk_mean "$use_topk_mean" \
        --norm_strategy "$norm_strategy" \
        --no_reference_ratio "$no_ref_ratio" \
        --log_root "$LOG_ROOT" \
        --des "$exp_name"
    done
  done
done
