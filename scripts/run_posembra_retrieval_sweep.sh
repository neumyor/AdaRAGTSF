#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")")"
cd "$PROJECT_ROOT"

DATASETS=(ettm1 weather traffic electricity)
RETRIEVAL_TYPES=(pacf full_sequence tail_focus)

declare -A ROOT_PATHS=(
  [ettm1]="./data/ETT/"
  [weather]="./data/weather/"
  [traffic]="./data/traffic/"
  [electricity]="./data/electricity/"
)

declare -A DATA_FILES=(
  [ettm1]="ETTm1.csv"
  [weather]="weather.csv"
  [traffic]="traffic.csv"
  [electricity]="electricity.csv"
)

declare -A CHANNEL_DIM=(
  [ettm1]=7
  [weather]=21
  [traffic]=30
  [electricity]=30
)

declare -A CHANNEL_LIMITS=(
  [ettm1]=-1
  [weather]=-1
  [traffic]=30
  [electricity]=30
)

declare -A DATASET_MODE=(
  [ettm1]="ETTm1"
  [weather]="custom"
  [traffic]="custom"
  [electricity]="custom"
)

LOG_ROOT="./logs/PosEmbRA_retrieval_sweep"
mkdir -p "$LOG_ROOT"

for dataset in "${DATASETS[@]}"; do
  for retrieval in "${RETRIEVAL_TYPES[@]}"; do
    exp_name="posembra_${dataset}_${retrieval}_sl512_pl96"
    cmd=(python run.py
      --task_name long_term_forecast
      --is_training 1
      --model PosEmbRA
      --data "${DATASET_MODE[$dataset]}"
      --root_path "${ROOT_PATHS[$dataset]}"
      --data_path "${DATA_FILES[$dataset]}"
      --features M
      --target OT
      --freq h
      --enc_in "${CHANNEL_DIM[$dataset]}"
      --dec_in "${CHANNEL_DIM[$dataset]}"
      --c_out "${CHANNEL_DIM[$dataset]}"
      --seq_len 512
      --label_len 48
      --pred_len 96
      --kb_stride 16
      --train_epochs 10
      --batch_size 32
      --learning_rate 0.001
      --log_root "$LOG_ROOT/${dataset}"
      --des "$exp_name"
      --topk 10
      --use_topk_mean 10
      --norm_strategy hist_norm_concat
      --seg_embed_type learnable
      --no_reference_ratio 0
      --retrieval_type "$retrieval"
      --retrieval_tail_length 64
    )

    if [[ "${CHANNEL_LIMITS[$dataset]}" -gt 0 ]]; then
      cmd+=(--channel_limit "${CHANNEL_LIMITS[$dataset]}")
    fi

    echo "[Run] Dataset=${dataset} Retrieval=${retrieval}"
    "${cmd[@]}"
  done
done
