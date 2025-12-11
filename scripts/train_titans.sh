#!/bin/bash

# Train Titans on Traffic dataset
python run.py \
    --model Titans \
    --data custom \
    --root_path ./data/traffic/ \
    --data_path traffic.csv \
    --channel_limit 30 \
    --enc_in 30 \
    --dec_in 30 \
    --c_out 30 \
    --seq_len 192 \
    --pred_len 96 \
    --d_model 512 \
    --n_heads 8 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --des "Titans_Traffic" \
    --log_root "./logs/Titans/"

# Train Titans on ETTm1 dataset
python run.py \
    --model Titans \
    --data ETTm1 \
    --root_path ./data/ETT/ \
    --data_path ETTm1.csv \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --seq_len 192 \
    --pred_len 96 \
    --d_model 64 \
    --n_heads 8 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --num_workers 0 \
    --titans_mem_chunk 64 \
    --titans_mem_mlp_depth 1 \
    --titans_mem_mlp_expansion 2.0 \
    --no-titans_mem_use_momentum \
    --des "Titans_ETTm1" \
    --log_root "./logs/Titans/"

# Train Titans on Weather dataset
python run.py \
    --model Titans \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 192 \
    --pred_len 96 \
    --d_model 64 \
    --n_heads 8 \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --num_workers 0 \
    --titans_mem_chunk 64 \
    --titans_mem_mlp_depth 1 \
    --titans_mem_mlp_expansion 2.0 \
    --no-titans_mem_use_momentum \
    --des "Titans_Weather" \
    --log_root "./logs/Titans/"
