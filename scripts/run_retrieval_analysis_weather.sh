#!/usr/bin/env bash
set -euo pipefail

# Retrieval analysis runs for Weather dataset with multiple input lengths
# Outputs saved under ./logs/, adjust paths as needed.

ROOT=/home/wangjing/RAFLib
SCRIPT=${ROOT}/tools/retrieval_analysis.py
RUN_PY=${ROOT}/run.py
ROOT_PATH=/home/wangjing/RAFLib/data/weather/
DATA_PATH=weather.csv
RETRIEVAL_CACHE=./cache/fusion_weather/
DEVICE=cuda
TOPK=10
KB_STRIDE=4
ENC_IN=21
DEC_IN=21
C_OUT=21
HIDDEN_DIM=24
PRED_LEN=96
NORMALIZE_FLAG="--normalize_embeddings"

# TimeBase training hyperparams (shared)
TRAIN_EPOCHS=5
BATCH_SIZE=32
LEARNING_RATE=1e-3
NUM_WORKERS=4
LABEL_LEN=48
PERIOD_LEN=24
BASIS_NUM=8

mkdir -p ./logs
mkdir -p $(dirname ${RETRIEVAL_CACHE}) || true

#########################
# Phase 1: train all TimeBase models
#########################
# for SEQ_LEN in 720; do
#   LOG_DIR=./logs/long_term_forecast_TimeBase_Weather_sl${SEQ_LEN}_pl${PRED_LEN}
#   mkdir -p "${LOG_DIR}"
#   echo "[TRAIN] TimeBase seq_len=${SEQ_LEN} -> logs at ${LOG_DIR}"
#   python -u "${RUN_PY}" \
#     --task_name long_term_forecast \
#     --model_id TimeBase_Weather_${SEQ_LEN}_${PRED_LEN} \
#     --model TimeBase \
#     --data custom \
#     --root_path "${ROOT_PATH}" \
#     --data_path "${DATA_PATH}" \
#     --features M \
#     --target OT \
#     --freq h \
#     --seq_len ${SEQ_LEN} \
#     --label_len ${LABEL_LEN} \
#     --pred_len ${PRED_LEN} \
#     --enc_in ${ENC_IN} \
#     --dec_in ${DEC_IN} \
#     --c_out ${C_OUT} \
#     --hidden_dim ${HIDDEN_DIM} \
#     --period_len ${PERIOD_LEN} \
#     --basis_num ${BASIS_NUM} \
#     --train_epochs ${TRAIN_EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --learning_rate ${LEARNING_RATE} \
#     --num_workers ${NUM_WORKERS} \
#     --log_dir "${LOG_DIR}" \
#     --gpu_auto \
#     --is_training 1
#   echo "[TRAIN DONE] seq_len=${SEQ_LEN}"
#   echo
# done

#########################
# Phase 2: run retrieval analysis for each trained model
#########################
for SEQ_LEN in 96 192 336 720; do
  LOG_DIR=./logs/long_term_forecast_TimeBase_Weather_sl${SEQ_LEN}_pl${PRED_LEN}
  CKPT="${LOG_DIR}/checkpoints/checkpoint.pth"
  OUT=./logs/weather_retrieval_seq_len_analysis/seq_len_${SEQ_LEN}/report.json
  echo "[ANALYZE] seq_len=${SEQ_LEN} -> report: ${OUT} (ckpt: ${CKPT})"
  python -u "${SCRIPT}" \
    --data custom \
    --root_path "${ROOT_PATH}" \
    --data_path "${DATA_PATH}" \
    --seq_len ${SEQ_LEN} \
    --pred_len ${PRED_LEN} \
    --enc_in ${ENC_IN} \
    --hidden_dim 192 \
    --ckpt_path "${CKPT}" \
    --topk ${TOPK} \
    --retrieval_cache_dir "${RETRIEVAL_CACHE}" \
    --kb_stride ${KB_STRIDE} \
    --device ${DEVICE} \
    --verbose \
    --viz_root ./logs/weather_retrieval_seq_len_analysis \
    ${NORMALIZE_FLAG}

  echo "[ANALYZE DONE] seq_len=${SEQ_LEN} -> ${OUT}"
  echo
done

echo "All runs complete. Logs and reports saved under ./logs/ and ${RETRIEVAL_CACHE}" 
