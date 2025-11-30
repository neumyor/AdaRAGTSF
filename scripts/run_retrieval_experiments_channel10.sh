#!/usr/bin/env bash
set -euo pipefail

# Run two groups of retrieval experiments for Weather, Weather_raw and Traffic
# Group 1: load ckpt, normalize_embeddings OFF
# Group 2: no ckpt (IdentityEncoder), normalize_embeddings ON
# channel_limit is set to 10 for all runs

ROOT=/home/wangjing/RAFLib
SCRIPT=${ROOT}/tools/retrieval_analysis.py
DEVICE=cuda
TOPK=10
KB_STRIDE=4
SEQ_LEN=192
PRED_LEN=96
CHANNEL_LIMIT=10

mkdir -p ./logs

#########################
# Weather (custom)
#########################
ROOT_PATH_WEATHER=${ROOT}/data/weather/
DATA_PATH_WEATHER=weather.csv
RETRIEVAL_CACHE_WEATHER=./cache/fusion_weather/
LOG_DIR_WEATHER=./logs/long_term_forecast_TimeBase_Weather_sl${SEQ_LEN}_pl${PRED_LEN}
CKPT_WEATHER="${LOG_DIR_WEATHER}/checkpoints/checkpoint.pth"
ENC_IN_WEATHER=21

echo "===================="
echo "Weather: seq_len=${SEQ_LEN}, pred_len=${PRED_LEN}"
echo "===================="

# Group 1: use ckpt, no normalize
echo "[Weather Group1] using ckpt, normalize_embeddings=OFF"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_WEATHER}" \
  --data_path "${DATA_PATH_WEATHER}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_WEATHER} \
  --hidden_dim 192 \
  --ckpt_path ${CKPT_WEATHER} \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/weather_group1 \
  --channel_limit ${CHANNEL_LIMIT}

# Group 2: no ckpt (identity), normalize_embeddings ON
# For IdentityEncoder, hidden_dim must equal seq_len
echo "[Weather Group2] identity encoder (no ckpt), normalize_embeddings=ON"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_WEATHER}" \
  --data_path "${DATA_PATH_WEATHER}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_WEATHER} \
  --hidden_dim ${SEQ_LEN} \
  --ckpt_path "" \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/weather_group2 \
  --normalize_embeddings \
  --channel_limit ${CHANNEL_LIMIT}

#########################
# Weather raw (raw sequences)
#########################
ROOT_PATH_WEATHER_RAW=${ROOT}/data/weather/
DATA_PATH_WEATHER_RAW=weather.csv
RETRIEVAL_CACHE_WEATHER_RAW=./cache/fusion_weather_raw/
ENC_IN_WEATHER_RAW=21

echo "===================="
echo "Weather_raw: seq_len=${SEQ_LEN}, pred_len=${PRED_LEN}"
echo "===================="

# Group 1: use ckpt (if exists) - here we reuse same ckpt path as TimeBase trained model
echo "[Weather_raw Group1] using ckpt (if available), normalize_embeddings=OFF"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_WEATHER_RAW}" \
  --data_path "${DATA_PATH_WEATHER_RAW}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_WEATHER_RAW} \
  --hidden_dim 192 \
  --ckpt_path ${CKPT_WEATHER} \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER_RAW}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/weather_raw_group1 \
  --channel_limit ${CHANNEL_LIMIT}

# Group 2: identity encoder + normalize
echo "[Weather_raw Group2] identity encoder (no ckpt), normalize_embeddings=ON"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_WEATHER_RAW}" \
  --data_path "${DATA_PATH_WEATHER_RAW}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_WEATHER_RAW} \
  --hidden_dim ${SEQ_LEN} \
  --ckpt_path "" \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_WEATHER_RAW}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/weather_raw_group2 \
  --normalize_embeddings \
  --channel_limit ${CHANNEL_LIMIT}

#########################
# Traffic
#########################
ROOT_PATH_TRAFFIC=${ROOT}/data/traffic/
DATA_PATH_TRAFFIC=traffic.csv
RETRIEVAL_CACHE_TRAFFIC=./cache/fusion_traffic/
LOG_DIR_TRAFFIC=./logs/long_term_forecast_TimeBase_Traffic_sl${SEQ_LEN}_pl${PRED_LEN}
CKPT_TRAFFIC="${LOG_DIR_TRAFFIC}/checkpoints/checkpoint.pth"
ENC_IN_TRAFFIC=862

echo "===================="
echo "Traffic: seq_len=${SEQ_LEN}, pred_len=${PRED_LEN}"
echo "===================="

# Group 1: use ckpt, no normalize
echo "[Traffic Group1] using ckpt, normalize_embeddings=OFF"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_TRAFFIC}" \
  --data_path "${DATA_PATH_TRAFFIC}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_TRAFFIC} \
  --hidden_dim 192 \
  --ckpt_path ${CKPT_TRAFFIC} \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_TRAFFIC}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/traffic_group1 \
  --channel_limit ${CHANNEL_LIMIT}

# Group 2: identity encoder + normalize
echo "[Traffic Group2] identity encoder (no ckpt), normalize_embeddings=ON"
python -u "${SCRIPT}" \
  --data custom \
  --root_path "${ROOT_PATH_TRAFFIC}" \
  --data_path "${DATA_PATH_TRAFFIC}" \
  --seq_len ${SEQ_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN_TRAFFIC} \
  --hidden_dim ${SEQ_LEN} \
  --ckpt_path "" \
  --topk ${TOPK} \
  --retrieval_cache_dir "${RETRIEVAL_CACHE_TRAFFIC}" \
  --kb_stride ${KB_STRIDE} \
  --device ${DEVICE} \
  --verbose \
  --viz_root ./logs/traffic_group2 \
  --normalize_embeddings \
  --channel_limit ${CHANNEL_LIMIT}

echo "All experiments submitted. Check ./logs for outputs and ./cache for retrieval caches."
