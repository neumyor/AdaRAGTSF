#!/bin/bash
set -euo pipefail

# PhaseFormer Weather experiments across four horizons, using recommended configs.

python run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --model PhaseFormer \
    --model_id weather_192_96_phaseformer \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --features M \
    --target OT \
    --freq h \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 192 \
    --label_len 48 \
    --pred_len 96 \
    --latent_dim 8 \
    --phase_layers 3 \
    --period_len 24 \
    --phase_encoder_hidden 32 \
    --predictor_hidden 64 \
    --phase_num_routers 8 \
    --phase_attn_heads 1 \
    --train_epochs 10 \
    --patience 5 \
    --itr 1 \
    --num_workers 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --seed 2021 \
    --des "PhaseFormerRevNormPCCB_Weather_192-96" \
    --log_root "./logs/PhaseFormerRevNormPCCB/"
