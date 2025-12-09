#!/bin/bash

# Train Titans on Traffic dataset
# python run.py \
#     --model Titans \
#     --data custom \
#     --root_path ./data/traffic/ \
#     --data_path traffic.csv \
#     --features M \
#     --enc_in 862 \
#     --dec_in 862 \
#     --c_out 862 \
#     --seq_len 192 \
#     --label_len 48 \
#     --pred_len 96 \
#     --d_model 512 \
#     --n_heads 8 \
#     --dropout 0.1 \
#     --train_epochs 10 \
#     --batch_size 32 \
#     --learning_rate 0.0005 \
#     --des "Titans_Traffic"

# Train Titans on ETTm1 dataset
python run.py \
    --model Titans \
    --data ETTm1 \
    --root_path ./data/ETT/ \
    --data_path ETTm1.csv \
    --features M \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --seq_len 96 \
    --label_len 168 \
    --pred_len 96 \
    --d_model 64 \
    --n_heads 8 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.0005 \
    --titans_mem_chunk 64 \
    --titans_mem_mlp_depth 1 \
    --titans_mem_mlp_expansion 2.0 \
    --no-titans_mem_use_momentum \
    --des "Titans_ETTm1"

# Train Titans on Weather dataset
python run.py \
    --model Titans \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --features M \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --d_model 64 \
    --n_heads 8 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.0005 \
    --titans_mem_chunk 64 \
    --titans_mem_mlp_depth 1 \
    --titans_mem_mlp_expansion 2.0 \
    --no-titans_mem_use_momentum \
    --des "Titans_Weather"
