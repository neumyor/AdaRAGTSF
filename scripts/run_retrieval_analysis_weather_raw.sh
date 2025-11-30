#!/usr/bin/env bash
set -euo pipefail

# Retrieval analysis runs for Weather dataset with multiple input lengths
# Outputs saved under ./logs/, adjust paths as needed.

ROOT=/home/wangjing/RAFLib
SCRIPT=${ROOT}/tools/retrieval_analysis.py
RUN_PY=${ROOT}/run.py
ROOT_PATH=/home/wangjing/RAFLib/data/weather/
DATA_PATH=weather.csv
RETRIEVAL_CACHE=./cache/fusion_weather_raw/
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

for SEQ_LEN in 96 192 336 720; do
  OUT=./logs/weather_raw_retrieval_seq_len_analysis/seq_len_${SEQ_LEN}/report.json
  echo "[ANALYZE] seq_len=${SEQ_LEN} -> report: ${OUT} retrieval on raw sequences"
  python -u "${SCRIPT}" \
    --data custom \
    --root_path "${ROOT_PATH}" \
    --data_path "${DATA_PATH}" \
    --seq_len ${SEQ_LEN} \
    --pred_len ${PRED_LEN} \
    --enc_in ${ENC_IN} \
    --hidden_dim ${SEQ_LEN} \
    --topk ${TOPK} \
    --retrieval_cache_dir "${RETRIEVAL_CACHE}" \
    --kb_stride ${KB_STRIDE} \
    --device ${DEVICE} \
    --verbose \
    --viz_root ./logs/weather_raw_retrieval_seq_len_analysis \
    ${NORMALIZE_FLAG}

  echo "[ANALYZE DONE] seq_len=${SEQ_LEN} -> ${OUT}"
  echo
done

echo "All runs complete. Logs and reports saved under ./logs/ and ${RETRIEVAL_CACHE}" 
