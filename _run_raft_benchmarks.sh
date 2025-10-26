#!/usr/bin/env bash
set -euo pipefail

# RAFT benchmark runner for ETTh1, ETTm1, Weather
# Notes on parameter choices:
# - seq_len=720: one month of hourly data (ETT) or a comparable long context for Weather
# - pred_len=96: common horizon in literature; can be adjusted to 192/336/720 as needed
# - n_period=3: consistent with model defaults and per-period retrieval design
# - topk=20: stable for retrieval aggregation; candidate_weight_tau controls softness of weighting
# - batch_size=32, train_epochs=10: moderate training budget; adjust to your compute budget
# - candidate_weight_tau=0.1: sharper distribution; increase for smoother averaging

cd /home/niuyiming/RAFT

# Select physical GPU; override by setting GPU_ID before running
GPU_ID=${GPU_ID:-3}
COMMON_GPU_ARGS=(--gpu "${GPU_ID}" --no-gpu_auto --strict_physical_device)

# Common model/data hyperparameters
SEQ_LEN=720
PRED_LEN=96
N_PERIOD=3
TOPK=20
TAU=0.1
EPOCHS=10
BATCH=32

LOG_ROOT=./logs

run_raft() {
  local DATA_NAME="$1" ROOT="$2" FILE="$3" ENC_IN="$4" C_OUT="$5" LOG_TAG="$6"
  local LOG_DIR="${LOG_ROOT}/raft_${DATA_NAME}_sl${SEQ_LEN}_pl${PRED_LEN}_${LOG_TAG}"

  echo "[INFO] Running RAFT on ${DATA_NAME} -> ${FILE} (enc_in=${ENC_IN})"
  python run.py \
    --model RAFT \
    --task_name long_term_forecast \
    --data "${DATA_NAME}" \
    --root_path "${ROOT}" \
    --data_path "${FILE}" \
    --features M \
    --target OT \
    --seq_len ${SEQ_LEN} \
    --pred_len ${PRED_LEN} \
    --enc_in ${ENC_IN} \
    --dec_in ${ENC_IN} \
    --c_out ${C_OUT} \
    --n_period ${N_PERIOD} \
    --topk ${TOPK} \
    --candidate_weight_tau ${TAU} \
    --train_epochs ${EPOCHS} \
    --batch_size ${BATCH} \
    --learning_rate 0.001 \
    --num_workers 8 \
    --log_dir "${LOG_DIR}" \
    "${COMMON_GPU_ARGS[@]}"
}

# ETTh1 (hourly ETT)
run_raft ETTh1 ./data/ETT/ ETTh1.csv 7 7 etth1

# ETTm1 (15-minute ETT)
run_raft ETTm1 ./data/ETT/ ETTm1.csv 7 7 ettm1

# Weather dataset (multivariate)
run_raft custom ./data/weather/ weather.csv 21 21 weather

echo "[DONE] All RAFT runs completed."


