#!/bin/bash

# Train ConcatRetrievalRA on the traffic dataset under three difficulty modes.
# Requires precomputed difficulty npy files (mae/mse + indices) stored in DIFFICULTY_RESULTS_DIR.

set -euo pipefail

SEQ_LENS=(192 336)
NORM_MODES=(local_revin)
DIFFICULTY_MODES=(original difficulty-hard-gate difficulty-soft-gate)

# Update this path if you generated difficulty npy files elsewhere.
DIFFICULTY_RESULTS_DIR="./logs/long_term_forecast_13-57-49_PhaseFormer_custom_PhaseFormer_traffic_192_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0/results"

# Hyperparameters for the gates
HARD_GATE_THRESHOLD=0.7
HARD_GATE_LOW_SCALE=0.0
HARD_GATE_HIGH_SCALE=1.0
SOFT_GATE_HIDDEN_DIM=16
DEFAULT_DIFFICULTY_VALUE=0.0

for SEQ_LEN in "${SEQ_LENS[@]}"; do
    for NORM_MODE in "${NORM_MODES[@]}"; do
        for DIFF_MODE in "${DIFFICULTY_MODES[@]}"; do
            echo "Running ConcatRetrievalRA | seq_len=${SEQ_LEN} | norm=${NORM_MODE} | difficulty=${DIFF_MODE}"

            COMMON_ARGS=(
                python run.py
                --model ConcatRetrievalRA
                --data custom
                --root_path ./data/traffic/
                --data_path traffic.csv
                --channel_limit 30
                --enc_in 30
                --dec_in 30
                --c_out 30
                --seq_len "${SEQ_LEN}"
                --pred_len 96
                --topk 1
                --kb_stride 4
                --latent_dim 8
                --phase_layers 2
                --period_len 24
                --phase_encoder_hidden 16
                --predictor_hidden 32
                --phase_num_routers 4
                --phase_attn_heads 4
                --train_epochs 10
                --batch_size 32
                --learning_rate 0.001
                --concat_norm_mode "${NORM_MODE}"
                --difficulty_mode "${DIFF_MODE}"
            )

            EXTRA_ARGS=()
            if [[ "${DIFF_MODE}" != "original" ]]; then
                EXTRA_ARGS+=(
                    --difficulty_results_dir "${DIFFICULTY_RESULTS_DIR}"
                    --default_difficulty_value "${DEFAULT_DIFFICULTY_VALUE}"
                )
            fi

            if [[ "${DIFF_MODE}" == "difficulty-hard-gate" ]]; then
                EXTRA_ARGS+=(
                    --hard_gate_threshold "${HARD_GATE_THRESHOLD}"
                    --hard_gate_low_scale "${HARD_GATE_LOW_SCALE}"
                    --hard_gate_high_scale "${HARD_GATE_HIGH_SCALE}"
                )
            elif [[ "${DIFF_MODE}" == "difficulty-soft-gate" ]]; then
                EXTRA_ARGS+=(
                    --soft_gate_hidden_dim "${SOFT_GATE_HIDDEN_DIM}"
                )
            fi

            OUTPUT_DES="ConcatRetrievalRA_traffic_${SEQ_LEN}_96_${NORM_MODE}_${DIFF_MODE}"

            "${COMMON_ARGS[@]}" \
                "${EXTRA_ARGS[@]}" \
                --des "${OUTPUT_DES}"
        done
    done
done
