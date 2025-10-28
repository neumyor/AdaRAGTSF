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

# Move to repo root (absolute path to ensure correctness)
cd /home/wangjing/RAFLib

# Select physical GPU; override by setting GPU_ID before running
GPU_ID=${GPU_ID:-0}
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

# FAISS backend defaults (datasets here have ~thousands of windows, prefer FLAT)
RETRIEVAL_BACKEND=faiss
FAISS_INDEX=flat          # flat|ivf_flat|ivf_pq; FLAT avoids training and is best for small N
FAISS_METRIC=ip           # ip ~= cosine (with L2-normalized vecs); use l2 for L2 distance
FAISS_NLIST=256           # only used for IVF; keep small if switching to ivf_flat
FAISS_NPROBE=8            # only used for IVF; ~NLIST/16 is a good start
FAISS_PQ_M=64             # only used when FAISS_INDEX=ivf_pq
FAISS_PQ_BITS=8           # only used when FAISS_INDEX=ivf_pq

run_raft() {
  local DATA_NAME="$1" ROOT="$2" FILE="$3" ENC_IN="$4" C_OUT="$5" LOG_TAG="$6"
  local LOG_DIR="${LOG_ROOT}/raft_${DATA_NAME}_sl${SEQ_LEN}_pl${PRED_LEN}_${LOG_TAG}"

  echo "[INFO] Running RAFT on ${DATA_NAME} -> ${FILE} (enc_in=${ENC_IN})"

  # Dynamic FAISS tuning by dataset scale for faster retrieval
  # Heuristics:
  # - FLAT is good for small N (<= 10k)
  # - IVF_FLAT with NLIST ~ sqrt(N) and NPROBE ~ NLIST/8..1/16 for medium N
  local INDEX="${FAISS_INDEX}" NLIST="${FAISS_NLIST}" NPROBE="${FAISS_NPROBE}"
  case "${DATA_NAME}" in
    ETTh1)
      INDEX=ivf_flat
      NLIST=128
      NPROBE=16
      ;;
    ETTm1)
      INDEX=ivf_flat
      NLIST=512
      NPROBE=32
      ;;
    custom)
      INDEX=ivf_flat
      NLIST=1024
      NPROBE=64
      ;;
    *)
      ;;
  esac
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
    --topm ${TOPK} \
    --retrieval_backend ${RETRIEVAL_BACKEND} \
    --faiss_index ${INDEX} \
    --faiss_metric ${FAISS_METRIC} \
    --faiss_nlist ${NLIST} \
    --faiss_nprobe ${NPROBE} \
    --faiss_pq_m ${FAISS_PQ_M} \
    --faiss_pq_bits ${FAISS_PQ_BITS} \
    --candidate_weight_tau ${TAU} \
    --train_epochs ${EPOCHS} \
    --batch_size ${BATCH} \
    --learning_rate 0.001 \
    --num_workers 8 \
    --log_dir "${LOG_DIR}" \
    "${COMMON_GPU_ARGS[@]}"
}

# # ETTh1 (hourly ETT)
# run_raft ETTh1 ./data/ETT/ ETTh1.csv 7 7 etth1

# # ETTm1 (15-minute ETT)
# run_raft ETTm1 ./data/ETT/ ETTm1.csv 7 7 ettm1

# Weather dataset (multivariate)
run_raft custom ./data/weather/ weather.csv 21 21 weather

echo "[DONE] All RAFT runs completed."


