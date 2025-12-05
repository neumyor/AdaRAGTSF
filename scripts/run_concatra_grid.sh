#!/bin/bash

# Train ConcatRetrievalRA and PhaseFormer on traffic dataset with Grid Search

# Fixed parameters (Sequence Lengths and Norm Modes)
SEQ_LENS=(192)
NORM_MODES=(local_revin)

# === Grid Search Hyperparameters ===
# 在这里定义你想搜索的值
PHASE_LAYERS_LIST=(1 2 3)       # 测试 phase layers 为 1, 2, 3
LATENT_DIMS_LIST=(8 16 32)      # 测试 latent dim 为 8, 16, 32

# Start Grid Search
for SEQ_LEN in "${SEQ_LENS[@]}"; do
    for NORM_MODE in "${NORM_MODES[@]}"; do
        for PHASE_LAYERS in "${PHASE_LAYERS_LIST[@]}"; do
            for LATENT_DIM in "${LATENT_DIMS_LIST[@]}"; do
                
                echo "----------------------------------------------------------------"
                echo "Training Start: SeqLen=$SEQ_LEN, Norm=$NORM_MODE, PhaseLayers=$PHASE_LAYERS, LatentDim=$LATENT_DIM"
                echo "----------------------------------------------------------------"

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
                    --kb_stride 6 \
                    --latent_dim $LATENT_DIM \
                    --phase_layers $PHASE_LAYERS \
                    --period_len 24 \
                    --phase_encoder_hidden 16 \
                    --predictor_hidden 32 \
                    --phase_num_routers 4 \
                    --phase_attn_heads 4 \
                    --train_epochs 20 \
                    --batch_size 32 \
                    --learning_rate 0.001 \
                    --concat_norm_mode $NORM_MODE \
                    --des "ConcatRetrievalRA_traffic_${SEQ_LEN}_96_${NORM_MODE}_pl${PHASE_LAYERS}_ld${LATENT_DIM}"

            done
        done
    done
done