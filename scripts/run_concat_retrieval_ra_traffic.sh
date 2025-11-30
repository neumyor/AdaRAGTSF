#!/bin/bash

# Train ConcatRetrievalRA on Traffic dataset with seq_len=720, pred_len=96

python run.py \
    --model ConcatRetrievalRA \
    --data custom \
    --root_path ./data/traffic/ \
    --data_path traffic.csv \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --seq_len 720 \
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
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --des "ConcatRetrievalRA_Traffic_720_96"

# Train PhaseFormer on Traffic dataset with seq_len=720, pred_len=96 (Baseline)
python run.py \
    --model PhaseFormer \
    --data custom \
    --root_path ./data/traffic/ \
    --data_path traffic.csv \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --seq_len 720 \
    --pred_len 96 \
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
    --des "PhaseFormer_Traffic_720_96"