#!/bin/bash

# Test ConcatRetrievalRA on traffic dataset with seq_len=192, pred_len=96, concat_norm_mode=local_revin, and different concat_scheme values

# List of concat_scheme values to test
CONCAT_SCHEMES=(in_context standard_rag history_align no_future)

# Test ConcatRetrievalRA for each concat_scheme
for SCHEME in "${CONCAT_SCHEMES[@]}"; do
    echo "Testing ConcatRetrievalRA with concat_scheme=$SCHEME"
    python run.py \
        --model ConcatRetrievalRA \
        --data custom \
        --root_path ./data/traffic/ \
        --data_path traffic.csv \
        --channel_limit 30 \
        --enc_in 30 \
        --dec_in 30 \
        --c_out 30 \
        --seq_len 192 \
        --pred_len 96 \
        --topk 1 \
        --kb_stride 6 \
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
        --concat_norm_mode local_revin \
        --concat_scheme $SCHEME \
        --des "ConcatRetrievalRA_traffic_local_revin_${SCHEME}"
done