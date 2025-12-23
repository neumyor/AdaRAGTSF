#!/bin/bash

# Train ConcatGateRA on the weather dataset with different normalization modes and
# random retrieval injection probabilities. Requires precomputed difficulty files.

set -euo pipefail

echo "Running ConcatGateRA | seq_len=192 | norm=local_revin | rand_prob=0.25"

python run.py \
    --model ConcatGateRA \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --channel_limit 21 \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 192 \
    --pred_len 96 \
    --topk 1 \
    --kb_stride 4 \
    --latent_dim 8 \
    --phase_layers 2 \
    --period_len 24 \
    --phase_encoder_hidden 16 \
    --predictor_hidden 32 \
    --phase_num_routers 4 \
    --phase_attn_heads 4 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --difficulty_mode "difficulty-hard-gate" \
    --concat_norm_mode "local_revin" \
    --difficulty_results_dir "logs/difficulty" \
    --difficulty_file_suffix "phaseformer_difficulty" \
    --difficulty_dataset_label "Weather" \
    --default_difficulty_value 0.0 \
    --hard_gate_threshold 0 \
    --random_gate_prob 0.25 \
    --des "ConcatGateRA_weather_192_96_local_revin_rand0.25_th0_nearby_72" \
    --use_nearby_emphasis \
    --nearby_last_values 72
