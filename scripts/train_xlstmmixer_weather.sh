#!/bin/bash
set -euo pipefail



# Train xLSTMMixer on Weather dataset (pred_len=96)
python run.py \
    --model xLSTMMixer \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --label_len 0 \
    --features M \
    --channel_limit -1 \
    --seq_len 32 \
    --pred_len 16 \
    --xlstm_embedding_dim 256 \
    --num_mem_tokens 2 \
    --xlstm_dropout 0.25 \
    --xlstm_conv1d_kernel_size 0 \
    --xlstm_num_heads 8 \
    --xlstm_num_blocks 1 \
    --backbone nlinear \
    --packing 1 \
    --decomposition_kernel 25 \
    --ablation_mode full \
    --use_revin \
    --loss MAE \
    --num_workers 4 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --train_epochs 2 \
    --seed 2021 \
    --des "xLSTMMixer_Weather" \
    --log_root "./logs/xLSTMMixer/"

# # Train xLSTMMixer on Weather dataset (pred_len=192)
# python run.py \
#     --model xLSTMMixer \
#     --data custom \
#     --root_path ./data/weather/ \
#     --data_path weather.csv \
#     --enc_in 21 \
#     --dec_in 21 \
#     --c_out 21 \
#     --label_len 0 \
#     --features M \
#     --channel_limit -1 \
#     --seq_len 512 \
#     --pred_len 192 \
#     --xlstm_embedding_dim 256 \
#     --num_mem_tokens 3 \
#     --xlstm_dropout 0.1 \
#     --xlstm_conv1d_kernel_size 0 \
#     --xlstm_num_heads 8 \
#     --xlstm_num_blocks 1 \
#     --backbone nlinear \
#     --packing 1 \
#     --decomposition_kernel 25 \
#     --ablation_mode full \
#     --use_revin \
#     --loss MAE \
#     --num_workers 4 \
#     --batch_size 128 \
#     --learning_rate 0.1 \
#     --train_epochs 5 \
#     --seed 2021 \
#     --des "xLSTMMixer_Weather_192_2021" \
#     --log_root "./logs/xLSTMMixer/"

# # Train xLSTMMixer on Weather dataset (pred_len=336)
# python run.py \
#     --model xLSTMMixer \
#     --data custom \
#     --root_path ./data/weather/ \
#     --data_path weather.csv \
#     --enc_in 21 \
#     --dec_in 21 \
#     --c_out 21 \
#     --label_len 0 \
#     --features M \
#     --channel_limit -1 \
#     --seq_len 512 \
#     --pred_len 336 \
#     --xlstm_embedding_dim 256 \
#     --num_mem_tokens 1 \
#     --xlstm_dropout 0.1 \
#     --xlstm_conv1d_kernel_size 0 \
#     --xlstm_num_heads 8 \
#     --xlstm_num_blocks 1 \
#     --backbone nlinear \
#     --packing 1 \
#     --decomposition_kernel 25 \
#     --ablation_mode full \
#     --use_revin \
#     --loss MAE \
#     --num_workers 4 \
#     --batch_size 128 \
#     --learning_rate 0.001 \
#     --train_epochs 5 \
#     --seed 2021 \
#     --des "xLSTMMixer_Weather_336_2021" \
#     --log_root "./logs/xLSTMMixer/"

# # Train xLSTMMixer on Weather dataset (pred_len=720)
# python run.py \
#     --model xLSTMMixer \
#     --data custom \
#     --root_path ./data/weather/ \
#     --data_path weather.csv \
#     --enc_in 21 \
#     --dec_in 21 \
#     --c_out 21 \
#     --label_len 0 \
#     --features M \
#     --channel_limit -1 \
#     --seq_len 768 \
#     --pred_len 720 \
#     --xlstm_embedding_dim 128 \
#     --num_mem_tokens 2 \
#     --xlstm_dropout 0.25 \
#     --xlstm_conv1d_kernel_size 0 \
#     --xlstm_num_heads 8 \
#     --xlstm_num_blocks 1 \
#     --backbone nlinear \
#     --packing 1 \
#     --decomposition_kernel 25 \
#     --ablation_mode full \
#     --use_revin \
#     --loss MAE \
#     --num_workers 4 \
#     --batch_size 32 \
#     --learning_rate 0.001 \
#     --train_epochs 5 \
#     --seed 2021 \
#     --des "xLSTMMixer_Weather_720_2021" \
#     --log_root "./logs/xLSTMMixer/"
