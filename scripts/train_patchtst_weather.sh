#!/bin/bash

# Train & evaluate PatchTST on the Weather dataset for the 192->96 forecasting setting.
# Run from the repository root: bash scripts/train_patchtst_weather.sh

set -euo pipefail

ROOT=./data/weather
DATA_FILE=weather.csv
ENC_IN=21
SEQ_LEN=192
LABEL_LEN=96
PRED_LEN=96

EPOCHS=20
BATCH=32
LR=5e-4
PATIENCE=10
NUM_WORKERS=4
SEED=42

D_MODEL=512
N_HEADS=8
E_LAYERS=3
D_LAYERS=1
D_FF=2048
PATCH_LEN=16
FACTOR=1
DROPOUT=0.2

MODEL_ID="PatchTST_Weather_sl${SEQ_LEN}_pl${PRED_LEN}"
DESC="PatchTST_weather_${SEQ_LEN}_${PRED_LEN}"
LOG_ROOT=./logs/PatchTST

mkdir -p "${LOG_ROOT}"

echo "[PatchTST] Weather seq_len=${SEQ_LEN} pred_len=${PRED_LEN}"

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id "${MODEL_ID}" \
  --model PatchTST \
  --data custom \
  --root_path "${ROOT}/" \
  --data_path "${DATA_FILE}" \
  --features M \
  --target OT \
  --freq h \
  --channel_limit "${ENC_IN}" \
  --enc_in "${ENC_IN}" \
  --dec_in "${ENC_IN}" \
  --c_out "${ENC_IN}" \
  --seq_len "${SEQ_LEN}" \
  --label_len "${LABEL_LEN}" \
  --pred_len "${PRED_LEN}" \
  --d_model "${D_MODEL}" \
  --n_heads "${N_HEADS}" \
  --e_layers "${E_LAYERS}" \
  --d_layers "${D_LAYERS}" \
  --d_ff "${D_FF}" \
  --factor "${FACTOR}" \
  --dropout "${DROPOUT}" \
  --embed timeF \
  --activation gelu \
  --use_norm 1 \
  --patch_len "${PATCH_LEN}" \
  --train_epochs "${EPOCHS}" \
  --batch_size "${BATCH}" \
  --patience "${PATIENCE}" \
  --learning_rate "${LR}" \
  --itr 1 \
  --num_workers "${NUM_WORKERS}" \
  --seed "${SEED}" \
  --loss MSE \
  --lradj none \
  --des "${DESC}" \
  --log_root "${LOG_ROOT}" \
  --gpu_auto \
  --no-strict_physical_device
