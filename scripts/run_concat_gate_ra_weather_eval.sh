#!/bin/bash

# Evaluate a trained ConcatGateRA weather model on the test split only.
# Usage:
#   ./scripts/run_concat_gate_ra_weather_eval.sh <experiment_dir> [threshold1 threshold2 ...]
# Example:
#   ./scripts/run_concat_gate_ra_weather_eval.sh \
#       logs/ConcatGateRA/long_term_forecast_18-31-08_ConcatGateRA_custom_ConcatGateRA_weather_192_96_local_revin_rand1_th0.3_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
#       0 0.3 0.5 0.7 0.9

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <experiment_dir>" >&2
    exit 1
fi

EXP_DIR="$1"
CHECKPOINT_PATH="${EXP_DIR}/checkpoints/checkpoint.pth"

if [[ ! -d "${EXP_DIR}" ]]; then
    echo "Experiment directory not found: ${EXP_DIR}" >&2
    exit 1
fi

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    echo "Checkpoint not found at ${CHECKPOINT_PATH}" >&2
    exit 1
fi

SEQ_LEN=192
LABEL_LEN=48
PRED_LEN=96
TOPK=1
KB_STRIDE=4
LATENT_DIM=8
PHASE_LAYERS=2
PERIOD_LEN=24
PHASE_ENCODER_HIDDEN=16
PREDICTOR_HIDDEN=32
PHASE_NUM_ROUTERS=4
PHASE_ATTN_HEADS=4
BATCH_SIZE=32
RANDOM_GATE_PROB=0.25
CONCAT_NORM_MODE="local_revin"
DIFFICULTY_RESULTS_DIR="logs/difficulty"
DIFFICULTY_FILE_SUFFIX="phaseformer_difficulty"
DIFFICULTY_DATASET_LABEL="Weather"
DEFAULT_DIFFICULTY_VALUE=0.0
DATA_ROOT="./data/weather/"
DATA_PATH="weather.csv"
CHANNEL_LIMIT=21
ENC_IN=21
DEC_IN=21
C_OUT=21

mkdir -p "${EXP_DIR}/eval_hardgate_0p0" \
    "${EXP_DIR}/eval_hardgate_0p3" \
    "${EXP_DIR}/eval_hardgate_0p5" \
    "${EXP_DIR}/eval_hardgate_0p7" \
    "${EXP_DIR}/eval_hardgate_0p9" \
    "${EXP_DIR}/eval_hardgate_1p0"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=0.0 | log_dir=${EXP_DIR}/eval_hardgate_0p0"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 0.0 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_0p0" \
    --des "weather_eval_hardgate_0p0"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=0.3 | log_dir=${EXP_DIR}/eval_hardgate_0p3"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 0.3 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_0p3" \
    --des "weather_eval_hardgate_0p3"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=0.5 | log_dir=${EXP_DIR}/eval_hardgate_0p5"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 0.5 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_0p5" \
    --des "weather_eval_hardgate_0p5"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=0.7 | log_dir=${EXP_DIR}/eval_hardgate_0p7"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 0.7 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_0p7" \
    --des "weather_eval_hardgate_0p7"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=0.9 | log_dir=${EXP_DIR}/eval_hardgate_0p9"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 0.9 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_0p9" \
    --des "weather_eval_hardgate_0p9"

echo "[Eval] Experiment: ${EXP_DIR} | hard_gate_threshold=1.0 | log_dir=${EXP_DIR}/eval_hardgate_1p0"
python run.py \
    --is_training 0 \
    --model ConcatGateRA \
    --data custom \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_PATH}" \
    --channel_limit "${CHANNEL_LIMIT}" \
    --enc_in "${ENC_IN}" \
    --dec_in "${DEC_IN}" \
    --c_out "${C_OUT}" \
    --seq_len "${SEQ_LEN}" \
    --label_len "${LABEL_LEN}" \
    --pred_len "${PRED_LEN}" \
    --topk "${TOPK}" \
    --kb_stride "${KB_STRIDE}" \
    --latent_dim "${LATENT_DIM}" \
    --phase_layers "${PHASE_LAYERS}" \
    --period_len "${PERIOD_LEN}" \
    --phase_encoder_hidden "${PHASE_ENCODER_HIDDEN}" \
    --predictor_hidden "${PREDICTOR_HIDDEN}" \
    --phase_num_routers "${PHASE_NUM_ROUTERS}" \
    --phase_attn_heads "${PHASE_ATTN_HEADS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "${CONCAT_NORM_MODE}" \
    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
    --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
    --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
    --hard_gate_threshold 1.0 \
    --random_gate_prob "${RANDOM_GATE_PROB}" \
    --eval_checkpoint "${CHECKPOINT_PATH}" \
    --log_dir "${EXP_DIR}/eval_hardgate_1p0" \
    --des "weather_eval_hardgate_1p0"
