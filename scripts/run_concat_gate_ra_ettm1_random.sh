#!/bin/bash

# Train ConcatGateRA on the ETTm1 dataset with different normalization modes and
# random retrieval injection probabilities. Requires precomputed difficulty files.

set -euo pipefail

SEQ_LENS=(192)
NORM_MODES=(local_revin)
RANDOM_GATE_PROBS=(0 1)

# Update if difficulty files live elsewhere
DIFFICULTY_RESULTS_DIR="logs/difficulty"
DIFFICULTY_FILE_SUFFIX="phaseformer_difficulty"
DIFFICULTY_DATASET_LABEL="ETTm1"
DEFAULT_DIFFICULTY_VALUE=0.0
HARD_GATE_THRESHOLD=0.3

for SEQ_LEN in "${SEQ_LENS[@]}"; do
    for NORM_MODE in "${NORM_MODES[@]}"; do
        for RAND_PROB in "${RANDOM_GATE_PROBS[@]}"; do
            echo "Running ConcatGateRA | seq_len=${SEQ_LEN} | norm=${NORM_MODE} | rand_prob=${RAND_PROB}"

            python run.py \
                --model ConcatGateRA \
                --data ETTm1 \
                --root_path ./data/ETT/ \
                --data_path ETTm1.csv \
                --enc_in 7 \
                --dec_in 7 \
                --c_out 7 \
                --seq_len "${SEQ_LEN}" \
                --pred_len 96 \
                --topk 1 \
                --kb_stride 12 \
                --latent_dim 8 \
                --phase_layers 2 \
                --period_len 24 \
                --phase_encoder_hidden 16 \
                --predictor_hidden 32 \
                --phase_num_routers 4 \
                --phase_attn_heads 4 \
                --train_epochs 20 \
                --batch_size 32 \
                --learning_rate 0.001 \
                --difficulty_mode "difficulty-hard-gate" \
                --concat_norm_mode "${NORM_MODE}" \
                --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}" \
                --difficulty_file_suffix "${DIFFICULTY_FILE_SUFFIX}" \
                --difficulty_dataset_label "${DIFFICULTY_DATASET_LABEL}" \
                --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}" \
                --hard_gate_threshold "${HARD_GATE_THRESHOLD}" \
                --random_gate_prob "${RAND_PROB}" \
                --des "ConcatGateRA_ETTm1_${SEQ_LEN}_96_${NORM_MODE}_rand${RAND_PROB}_th${HARD_GATE_THRESHOLD}"
        done
    done
done
