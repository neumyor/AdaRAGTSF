#!/usr/bin/env bash
set -euo pipefail

# Train PhaseFormer on Weather (seq_len=720, pred_len=96), then run TimeRAF using the trained checkpoint.
# Notes:
# - Ensure the PhaseFormer checkpoint path used for saving is the SAME as the path TimeRAF loads from.
# - GPU selection mirrors existing scripts: use GPU_ID env if provided; otherwise default to 0.

# 1) Move to repo root
cd /home/wangjing/RAFLib

# 2) Common configuration
GPU_ID=${GPU_ID:-0}
GPU_ARGS=(--gpu "${GPU_ID}" --no-gpu_auto --strict_physical_device)

LOG_ROOT=./logs

# Data: Weather dataset (multivariate; C=21)
ROOT=./data/weather/
FILE=weather.csv
DATA_ARG=custom
ENC=21
COUT=21

# Windows and training hyperparameters
SEQ_LEN=720
PRED_LEN=96
EPOCHS=10
BATCH=32
LR=0.001

# PhaseFormer backbone hyperparameters (aligned with _run_phaseformer_ra.sh)
LATENT_DIM=4
PHASE_LAYERS=3
PHASE_ENC_H=16
PRED_H=32
PHASE_NUM_ROUTERS=8
PHASE_ATTN_HEADS=4

COMMON_ARGS=(
  --data "${DATA_ARG}"
  --root_path "${ROOT}"
  --data_path "${FILE}"
  --seq_len "${SEQ_LEN}"
  --pred_len "${PRED_LEN}"
  --enc_in "${ENC}"
  --dec_in "${ENC}"
  --c_out "${COUT}"
  --itr 1
  --train_epochs "${EPOCHS}"
  --batch_size "${BATCH}"
  --learning_rate "${LR}"
  --latent_dim "${LATENT_DIM}"
  --phase_layers "${PHASE_LAYERS}"
  --phase_encoder_hidden "${PHASE_ENC_H}"
  --predictor_hidden "${PRED_H}"
  --phase_num_routers "${PHASE_NUM_ROUTERS}"
  --phase_attn_heads "${PHASE_ATTN_HEADS}"
)

echo "[INFO] Using physical GPU: ${GPU_ID}"

# 3) Train PhaseFormer (baseline; checkpoint will be consumed by TimeRAF)
EXP_PF_BASE="${LOG_ROOT}/pf_pretrain_phaseformer_weather_sl${SEQ_LEN}_pl${PRED_LEN}"
echo "================ Training PhaseFormer on Weather ================"
python run.py \
  --model PhaseFormer \
  "${COMMON_ARGS[@]}" \
  "${GPU_ARGS[@]}" \
  --log_dir "${EXP_PF_BASE}"

# Checkpoint path to reuse for TimeRAF
CKPT_PATH="${EXP_PF_BASE}/checkpoints/checkpoint.pth"
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "[ERROR] PhaseFormer checkpoint not found at: ${CKPT_PATH}" >&2
  exit 1
fi

# 4) Run TimeRAF using the trained PhaseFormer checkpoint
# Retrieval backend: FAISS flat + IP (cosine-equivalent with L2-normalized vectors)
EXP_TRF="${LOG_ROOT}/timeraft_weather_sl${SEQ_LEN}_pl${PRED_LEN}"
TOPK=20
FAISS_INDEX=flat
FAISS_METRIC=ip
FAISS_NLIST=256      # unused for FLAT; kept for easy switching
FAISS_NPROBE=8       # unused for FLAT; kept for easy switching
FAISS_PQ_M=64        # unused for FLAT; kept for easy switching
FAISS_PQ_BITS=8      # unused for FLAT; kept for easy switching

# TimeRAF-specific hyperparameters (explicit control)
RHO=0.2              # candidate augmentation probability
TAU_M=1.0            # teacher softmax temperature (KL)
TAU_S=1.0            # reranker softmax temperature
LAMBDA_RERANK=0.5    # KL loss weight
SHARE_TOWERS=1       # 1: share twin towers; 0: separate
TOWER_DROPOUT=0.0    # dropout for towers
FUSION_HIDDEN=1024   # hidden units for fusion MLP
FUSION_DROPOUT=0.0   # dropout for fusion MLP

echo "================ Training+Testing TimeRAF on Weather ================"
python run.py \
  --model TimeRAF \
  "${COMMON_ARGS[@]}" \
  --topk "${TOPK}" \
  --retrieval_backend faiss \
  --faiss_index "${FAISS_INDEX}" \
  --faiss_metric "${FAISS_METRIC}" \
  --faiss_nlist "${FAISS_NLIST}" \
  --faiss_nprobe "${FAISS_NPROBE}" \
  --faiss_pq_m "${FAISS_PQ_M}" \
  --faiss_pq_bits "${FAISS_PQ_BITS}" \
  --rho "${RHO}" \
  --tau_m "${TAU_M}" \
  --tau_s "${TAU_S}" \
  --lambda_rerank "${LAMBDA_RERANK}" \
  $( [[ "${SHARE_TOWERS}" == "1" ]] && echo "--share_towers" || echo "--no-share_towers" ) \
  --tower_dropout "${TOWER_DROPOUT}" \
  --fusion_hidden "${FUSION_HIDDEN}" \
  --fusion_dropout "${FUSION_DROPOUT}" \
  --phaseformer_ckpt "${CKPT_PATH}" \
  "${GPU_ARGS[@]}" \
  --log_dir "${EXP_TRF}"

echo "[DONE] PhaseFormer pretrain + TimeRAF run finished."


