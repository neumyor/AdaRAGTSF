#!/bin/bash
set -euo pipefail

# Default locations/IDs can be overridden via environment variables before invoking this script.
ROOT_PATH=${ROOT_PATH:-./data/weather/}
DATA_PATH=${DATA_PATH:-weather.csv}
MODEL_ID_PREFIX=${MODEL_ID_PREFIX:-weather}
LOG_ROOT=${LOG_ROOT:-./logs/CycleNet/}
RANDOM_SEED=${RANDOM_SEED:-2021}

MODEL_NAME=CycleNet
DATASET=custom
MODEL_TYPE=mlp
SEQ_LEN=192
ENC_IN=21
CYCLE_LEN=24
EPOCHS=10
PATIENCE=5
BATCH_SIZE=32
LEARNING_RATE=0.0002
FEATURES=M

# Train CycleNet on Weather dataset (pred_len=96)
python run.py \
    --is_training 1 \
    --model ${MODEL_NAME} \
    --data ${DATASET} \
    --root_path "${ROOT_PATH}" \
    --data_path "${DATA_PATH}" \
    --model_id ${MODEL_ID_PREFIX}_${SEQ_LEN}_96 \
    --features ${FEATURES} \
    --seq_len ${SEQ_LEN} \
    --pred_len 96 \
    --enc_in ${ENC_IN} \
    --dec_in ${ENC_IN} \
    --c_out ${ENC_IN} \
    --cycle ${CYCLE_LEN} \
    --model_type ${MODEL_TYPE} \
    --train_epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    --itr 1 \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LEARNING_RATE} \
    --seed ${RANDOM_SEED} \
    --des "CycleNet_Weather_96" \
    --log_root "${LOG_ROOT}"

# # Train CycleNet on Weather dataset (pred_len=192)
# python run.py \
#     --is_training 1 \
#     --model ${MODEL_NAME} \
#     --data ${DATASET} \
#     --root_path "${ROOT_PATH}" \
#     --data_path "${DATA_PATH}" \
#     --model_id ${MODEL_ID_PREFIX}_${SEQ_LEN}_192 \
#     --features ${FEATURES} \
#     --seq_len ${SEQ_LEN} \
#     --pred_len 192 \
#     --enc_in ${ENC_IN} \
#     --dec_in ${ENC_IN} \
#     --c_out ${ENC_IN} \
#     --cycle ${CYCLE_LEN} \
#     --model_type ${MODEL_TYPE} \
#     --train_epochs ${EPOCHS} \
#     --patience ${PATIENCE} \
#     --itr 1 \
#     --batch_size ${BATCH_SIZE} \
#     --learning_rate ${LEARNING_RATE} \
#     --seed ${RANDOM_SEED} \
#     --des "CycleNet_Weather_192" \
#     --log_root "${LOG_ROOT}"

# # Train CycleNet on Weather dataset (pred_len=336)
# python run.py \
#     --is_training 1 \
#     --model ${MODEL_NAME} \
#     --data ${DATASET} \
#     --root_path "${ROOT_PATH}" \
#     --data_path "${DATA_PATH}" \
#     --model_id ${MODEL_ID_PREFIX}_${SEQ_LEN}_336 \
#     --features ${FEATURES} \
#     --seq_len ${SEQ_LEN} \
#     --pred_len 336 \
#     --enc_in ${ENC_IN} \
#     --dec_in ${ENC_IN} \
#     --c_out ${ENC_IN} \
#     --cycle ${CYCLE_LEN} \
#     --model_type ${MODEL_TYPE} \
#     --train_epochs ${EPOCHS} \
#     --patience ${PATIENCE} \
#     --itr 1 \
#     --batch_size ${BATCH_SIZE} \
#     --learning_rate ${LEARNING_RATE} \
#     --seed ${RANDOM_SEED} \
#     --des "CycleNet_Weather_336" \
#     --log_root "${LOG_ROOT}"

# # Train CycleNet on Weather dataset (pred_len=720)
# python run.py \
#     --is_training 1 \
#     --model ${MODEL_NAME} \
#     --data ${DATASET} \
#     --root_path "${ROOT_PATH}" \
#     --data_path "${DATA_PATH}" \
#     --model_id ${MODEL_ID_PREFIX}_${SEQ_LEN}_720 \
#     --features ${FEATURES} \
#     --seq_len ${SEQ_LEN} \
#     --pred_len 720 \
#     --enc_in ${ENC_IN} \
#     --dec_in ${ENC_IN} \
#     --c_out ${ENC_IN} \
#     --cycle ${CYCLE_LEN} \
#     --model_type ${MODEL_TYPE} \
#     --train_epochs ${EPOCHS} \
#     --patience ${PATIENCE} \
#     --itr 1 \
#     --batch_size ${BATCH_SIZE} \
#     --learning_rate ${LEARNING_RATE} \
#     --seed ${RANDOM_SEED} \
#     --des "CycleNet_Weather_720" \
#     --log_root "${LOG_ROOT}"
