#!/bin/bash

# Train PhaseFormer on Traffic dataset
# python run.py \
#     --model PhaseFormer \
#     --data custom \
#     --root_path ./data/traffic/ \
#     --data_path traffic.csv \
#     --enc_in 862 \
#     --dec_in 862 \
#     --c_out 862 \
#     --seq_len 96 \
#     --pred_len 96 \
#     --latent_dim 8 \
#     --phase_layers 2 \
#     --period_len 24 \
#     --phase_encoder_hidden 16 \
#     --predictor_hidden 32 \
#     --phase_num_routers 1 \
#     --phase_attn_heads 4 \
#     --train_epochs 10 \
#     --batch_size 32 \
#     --learning_rate 0.001 \
#     --des "PhaseFormer_Traffic"

# Train PhaseFormer on ETTm1 dataset
python run.py \
    --model PhaseFormer \
    --data ETTm1 \
    --root_path ./data/ETT/ \
    --data_path ETTm1.csv \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --seq_len 336 \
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
    --des "PhaseFormer_ETTm1"

# Train PhaseFormer on Weather dataset
python run.py \
    --model PhaseFormer \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 96 \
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
    --des "PhaseFormer_Weather"