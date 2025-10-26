#!/usr/bin/env bash
set -euo pipefail

# 1) Activate conda env
# eval "$(conda shell.bash hook)"
# conda activate py310

# 2) Go to project root
cd /home/niuyiming/RAFT

# 3) Datasets to run
DATASETS=(ETTh1)

# 3.1) Log root (new unified layout)
LOG_ROOT="./logs"

for DATA in "${DATASETS[@]}"; do
  case "$DATA" in
    ETTh1)
      ROOT="./data/ETT/"; FILE="ETTh1.csv"; ENC=7; COUT=7; DATA_ARG="ETTh1" ;;
    ETTm1)
      ROOT="./data/ETT/"; FILE="ETTm1.csv"; ENC=7; COUT=7; DATA_ARG="ETTm1" ;;
    traffic)
      ROOT="./data/traffic/"; FILE="traffic.csv"; ENC=862; COUT=862; DATA_ARG="custom" ;;
    weather)
      ROOT="./data/weather/"; FILE="weather.csv"; ENC=21; COUT=21; DATA_ARG="custom" ;;
    *) echo "Unknown dataset: $DATA"; exit 1 ;;
  esac

  COMMON_ARGS="--data ${DATA_ARG} --root_path ${ROOT} --data_path ${FILE} \
    --seq_len 720 --pred_len 96 --enc_in ${ENC} --dec_in ${ENC} --c_out ${COUT} \
    --itr 1 --train_epochs 10 --batch_size 32 --learning_rate 0.001 \
    --latent_dim 4 --phase_layers 3 --phase_encoder_hidden 16 --predictor_hidden 32 \
    --phase_num_routers 8 --phase_attn_heads 4"

  # Baseline EXP dir (no retrieval)
  EXP_BASE="${LOG_ROOT}/pf_pretrain_phaseformer_${DATA}_sl720_pl96"

  echo "================ Dataset: ${DATA} ================"
  # 4) PhaseFormer (baseline, no retrieval)
  # Force a specific physical GPU (default to 3 if not provided)
  GPU_ID=${GPU_ID:-3}
  GPU_ARG="--gpu ${GPU_ID} --no-gpu_auto --strict_physical_device"
  echo "[INFO] Using physical GPU: ${GPU_ID}"
  python run.py \
    --model PhaseFormer \
    ${COMMON_ARGS} \
    ${GPU_ARG} \
    --log_dir "${EXP_BASE}"

  # 5) PhaseFormer + Retrieval (PhaseFormerRA, frozen => skip training, test only)
  CKPT_PATH="${EXP_BASE}/checkpoints/checkpoint.pth"

  # Retrieval (frozen, skip training, test only). Separate EXP dir
  EXP_RA_FROZEN="${LOG_ROOT}/pf_ra_frozen_${DATA}_sl720_pl96"
  python run.py \
    --model PhaseFormerRA \
    ${COMMON_ARGS} \
    --topk 20 \
    ${GPU_ARG} \
    --phaseformer_ckpt "${CKPT_PATH}" \
    --freeze_phaseformer 1 \
    --log_dir "${EXP_RA_FROZEN}"

  # 6) PhaseFormer + Retrieval with trainable decoder (enable training)
  # Retrieval (trainable)
  EXP_RA_TRAIN="${LOG_ROOT}/pf_ra_train_${DATA}_sl720_pl96"
  python run.py \
    --model PhaseFormerRA \
    ${COMMON_ARGS} \
    --topk 20 \
    ${GPU_ARG} \
    --phaseformer_ckpt "${CKPT_PATH}" \
    --freeze_phaseformer 0 \
    --log_dir "${EXP_RA_TRAIN}"
done