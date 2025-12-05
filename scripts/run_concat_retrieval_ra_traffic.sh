#!/bin/bash

# Train ConcatRetrievalRA and PhaseFormer on traffic dataset with different seq_len values: 96, 192, 336, 720

# List of seq_len values to test
SEQ_LENS=(192)

# Train ConcatRetrievalRA for each seq_len under different normalization modes
NORM_MODES=(local_revin)
for SEQ_LEN in "${SEQ_LENS[@]}"; do
    for NORM_MODE in "${NORM_MODES[@]}"; do
        echo "Training ConcatRetrievalRA with seq_len=$SEQ_LEN, concat_norm_mode=$NORM_MODE"
        python run.py \
            --model ConcatRetrievalRA \
            --data custom \
            --root_path ./data/traffic/ \
            --data_path traffic.csv \
            --channel_limit 30 \
            --enc_in 30 \
            --dec_in 30 \
            --c_out 30 \
            --seq_len $SEQ_LEN \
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
            --concat_norm_mode $NORM_MODE \
            --des "ConcatRetrievalRA_traffic_${SEQ_LEN}_96_${NORM_MODE}"
    done
done

# # Train PhaseFormer without RevIN for comparison
# for SEQ_LEN in "${SEQ_LENS[@]}"; do
#     echo "Training PhaseFormer (no RevIN) with seq_len=$SEQ_LEN"
#     python run.py \
#         --model PhaseFormer \
#         --data custom \
#         --root_path ./data/traffic/ \
#         --data_path traffic.csv \
#         --channel_limit 30 \
#         --enc_in 30 \
#         --dec_in 30 \
#         --c_out 30 \
#         --seq_len $SEQ_LEN \
#         --pred_len 96 \
#         --latent_dim 8 \
#         --phase_layers 2 \
#         --period_len 24 \
#         --phase_encoder_hidden 16 \
#         --predictor_hidden 32 \
#         --phase_num_routers 4 \
#         --phase_attn_heads 4 \
#         --train_epochs 10 \
#         --batch_size 32 \
#         --learning_rate 0.001 \
#         --no-use_revin \
#         --des "PhaseFormer_traffic_${SEQ_LEN}_96_noRevIN"
# done

# # Train PhaseFormer for each seq_len (Baseline)
# for SEQ_LEN in "${SEQ_LENS[@]}"; do
#     echo "Training PhaseFormer with seq_len=$SEQ_LEN"
#     python run.py \
#         --model PhaseFormer \
#         --data custom \
#         --root_path ./data/traffic/ \
#         --data_path traffic.csv \
#         --channel_limit 30 \
#         --enc_in 30 \
#         --dec_in 30 \
#         --c_out 30 \
#         --seq_len $SEQ_LEN \
#         --pred_len 96 \
#         --latent_dim 8 \
#         --phase_layers 2 \
#         --period_len 24 \
#         --phase_encoder_hidden 16 \
#         --predictor_hidden 32 \
#         --phase_num_routers 4 \
#         --phase_attn_heads 4 \
#         --train_epochs 10 \
#         --batch_size 32 \
#         --learning_rate 0.001 \
#         --des "PhaseFormer_traffic_${SEQ_LEN}_96"
# done