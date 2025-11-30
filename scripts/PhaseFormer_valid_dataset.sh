# Train PhaseFormer on Weather dataset
python run.py \
    --model PhaseFormer \
    --data custom \
    --root_path ./data/weather/ \
    --data_path weather.csv \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --seq_len 720 \
    --pred_len 96 \
    --latent_dim 128 \
    --phase_layers 3 \
    --period_len 24 \
    --phase_encoder_hidden 32 \
    --predictor_hidden 64 \
    --phase_num_routers 8 \
    --phase_attn_heads 4 \
    --train_epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --des "PhaseFormer_Weather_Validation"

