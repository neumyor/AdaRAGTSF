#!/usr/bin/env bash
set -euo pipefail

# Retrieval analysis runs for Weather and Traffic datasets (192-96 scenario)
# Supports both normalized and non-normalized embeddings
# Outputs saved under ./logs/, adjust paths as needed.

ROOT=/home/wangjing/RAFLib
SCRIPT=${ROOT}/tools/retrieval_analysis.py
RUN_PY=${ROOT}/run.py
SEQ_LEN=192
PRED_LEN=96

# Device and retrieval parameters
DEVICE=cuda
TOPK=10
KB_STRIDE=4
HIDDEN_DIM=192

mkdir -p ./logs

#########################
# Weather Dataset (192-96)
#########################

ROOT_PATH_WEATHER=/home/wangjing/RAFLib/data/weather/
DATA_PATH_WEATHER=weather.csv
RETRIEVAL_CACHE_WEATHER=./cache/fusion_weather/
LOG_DIR_WEATHER=./logs/long_term_forecast_TimeBase_Weather_sl${SEQ_LEN}_pl${PRED_LEN}
CKPT_WEATHER="${LOG_DIR_WEATHER}/checkpoints/checkpoint.pth"
ENC_IN_WEATHER=21
DEC_IN_WEATHER=21
C_OUT_WEATHER=21

mkdir -p $(dirname ${RETRIEVAL_CACHE_WEATHER}) || true

echo "=========================================="
echo "Weather Dataset - SEQ_LEN=${SEQ_LEN}, PRED_LEN=${PRED_LEN}"
echo "=========================================="

# Weather with normalize_embeddings
# echo "[Weather - With normalize_embeddings]"
# OUT_WEATHER_NORM=./logs/weather_retrieval_192_96/with_normalize/report.json
# echo "Output: ${OUT_WEATHER_NORM}"
# python -u "${SCRIPT}" \
#   --data custom \
#   --root_path "${ROOT_PATH_WEATHER}" \
#   --data_path "${DATA_PATH_WEATHER}" \
#   --seq_len ${SEQ_LEN} \
#   --pred_len ${PRED_LEN} \
#   --enc_in ${ENC_IN_WEATHER} \
#   --hidden_dim ${HIDDEN_DIM} \
#   --ckpt_path "${CKPT_WEATHER}" \
#   --topk ${TOPK} \
#   --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER}" \
#   --kb_stride ${KB_STRIDE} \
#   --device ${DEVICE} \
#   --verbose \
#   --viz_root ./logs/weather_retrieval_192_96/with_normalize \
#   --normalize_embeddings

# echo "[Weather - With normalize_embeddings] DONE"
# echo

# Weather without normalize_embeddings
# echo "[Weather - Without normalize_embeddings]"
# OUT_WEATHER_NO_NORM=./logs/weather_retrieval_192_96/without_normalize/report.json
# echo "Output: ${OUT_WEATHER_NO_NORM}"
# python -u "${SCRIPT}" \
#   --data custom \
#   --root_path "${ROOT_PATH_WEATHER}" \
#   --data_path "${DATA_PATH_WEATHER}" \
#   --seq_len ${SEQ_LEN} \
#   --pred_len ${PRED_LEN} \
#   --enc_in ${ENC_IN_WEATHER} \
#   --hidden_dim ${HIDDEN_DIM} \
#   --ckpt_path "${CKPT_WEATHER}" \
#   --topk ${TOPK} \
#   --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER}" \
#   --kb_stride ${KB_STRIDE} \
#   --device ${DEVICE} \
#   --verbose \
#   --viz_root ./logs/weather_retrieval_192_96/without_normalize

# echo "[Weather - Without normalize_embeddings] DONE"
# echo

#########################
# Traffic Dataset (192-96)
#########################

ROOT_PATH_TRAFFIC=/home/wangjing/RAFLib/data/traffic/
DATA_PATH_TRAFFIC=traffic.csv
RETRIEVAL_CACHE_TRAFFIC=./cache/fusion_traffic/
LOG_DIR_TRAFFIC=./logs/long_term_forecast_TimeBase_Traffic_sl${SEQ_LEN}_pl${PRED_LEN}
CKPT_TRAFFIC="${LOG_DIR_TRAFFIC}/checkpoints/checkpoint.pth"
ENC_IN_TRAFFIC=862
DEC_IN_TRAFFIC=862
C_OUT_TRAFFIC=862

mkdir -p $(dirname ${RETRIEVAL_CACHE_TRAFFIC}) || true

echo "=========================================="
echo "Traffic Dataset - SEQ_LEN=${SEQ_LEN}, PRED_LEN=${PRED_LEN}"
echo "=========================================="

# Traffic with normalize_embeddings
echo "[Traffic - With normalize_embeddings]"
OUT_TRAFFIC_NORM=./logs/traffic_retrieval_192_96/with_normalize/report.json
echo "Output: ${OUT_TRAFFIC_NORM}"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_TRAFFIC}" \
  --data_path "${DATA_PATH_TRAFFIC}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_TRAFFIC} \
  --hidden_dim ${HIDDEN_DIM} \
  --ckpt_path "${CKPT_TRAFFIC}" \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_TRAFFIC}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/traffic_retrieval_192_96/with_normalize \
  --normalize_embeddings

echo "[Traffic - With normalize_embeddings] DONE"
echo

# Traffic without normalize_embeddings
echo "[Traffic - Without normalize_embeddings]"
OUT_TRAFFIC_NO_NORM=./logs/traffic_retrieval_192_96/without_normalize/report.json
echo "Output: ${OUT_TRAFFIC_NO_NORM}"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_TRAFFIC}" \
  --data_path "${DATA_PATH_TRAFFIC}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_TRAFFIC} \
  --hidden_dim ${HIDDEN_DIM} \
  --ckpt_path "${CKPT_TRAFFIC}" \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_TRAFFIC}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/traffic_retrieval_192_96/without_normalize

echo "[Traffic - Without normalize_embeddings] DONE"
echo

echo "=========================================="
echo "All runs complete!"
echo "=========================================="
echo "Weather results:"
echo "  - With normalize: ${OUT_WEATHER_NORM}"
echo "  - Without normalize: ${OUT_WEATHER_NO_NORM}"
echo "Traffic results:"
echo "  - With normalize: ${OUT_TRAFFIC_NORM}"
echo "  - Without normalize: ${OUT_TRAFFIC_NO_NORM}"
echo "=========================================="
