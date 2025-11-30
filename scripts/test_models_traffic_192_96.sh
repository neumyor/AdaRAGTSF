#!/usr/bin/env bash
set -euo pipefail

# 测试 PatchMLP, xLSTMMixer, CycleNet 在 Traffic 数据集 (seq_len=192, pred_len=96) 上的预测效果。
# 每条命令显式列出：数据参数、窗口参数、通用架构参数、训练参数、以及该模型的专属超参数。
# 运行前请确保已安装依赖并位于仓库根目录。

ROOT=./data/traffic
DATA_FILE=traffic.csv
ENC_IN=862  # Traffic特征列数量（除 date 列）
SEQ_LEN=192
LABEL_LEN=96
PRED_LEN=96
LOG_ROOT=./logs
EPOCHS=5  # 可根据需要增大到10或更多
BATCH=32
LR=0.001

############################################
# 1. PatchMLP
############################################
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id PatchMLP_Traffic_sl${SEQ_LEN}_pl${PRED_LEN} \
  --model PatchMLP \
  --data custom \
  --root_path ${ROOT}/ \
  --data_path ${DATA_FILE} \
  --features M \
  --target OT \
  --freq h \
  --log_root ${LOG_ROOT} \
  --seq_len ${SEQ_LEN} \
  --label_len ${LABEL_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN} \
  --dec_in ${ENC_IN} \
  --c_out ${ENC_IN} \
  --d_model 256 \
  --e_layers 2 \
  --d_layers 1 \
  --n_heads 2 \
  --d_ff 512 \
  --moving_avg 25 \
  --factor 1 \
  --dropout 0.1 \
  --embed timeF \
  --activation gelu \
  --channel_independence 1 \
  --decomp_method moving_avg \
  --use_norm 1 \
  --down_sampling_layers 0 \
  --down_sampling_window 1 \
  --down_sampling_method None \
  --seg_len 48 \
  --n_period 3 \
  --topm 20 \
  --topk 20 \
  --patch_len 48 24 12 6 \
  --decomp_kernel 13 \
  --use_revin \
  --no-revin_affine \
  --revin_eps 1e-5 \
  --train_epochs ${EPOCHS} \
  --batch_size ${BATCH} \
  --patience 10 \
  --learning_rate ${LR} \
  --itr 1 \
  --num_workers 4 \
  --des traffic_patchmlp \
  --loss MSE \
  --lradj none \
  --p_hidden_dims 128 128 \
  --p_hidden_layers 2 \
  --augmentation_ratio 0 \
  --seed 0 \
  --use_dtw False \
  --no-use_amp \
  --gpu_auto \
  --no-strict_physical_device \
  --period_len 24 \
  --basis_num 8 \
  --hidden_dim 192 \
  --candidate_weight_tau 0.1 \
  --norm_eps 1e-6 \
  --norm_per_channel 1 \
  --grad_to_reranker 1 \
  --rho 0.2 \
  --tau_m 1.0 \
  --tau_s 1.0 \
  --lambda_rerank 0.5 \
  --share_towers \
  --tower_dropout 0.0 \
  --fusion_hidden 1024 \
  --fusion_dropout 0.0 \
  --latent_dim 128 \
  --phase_layers 1 \
  --phase_encoder_hidden 16 \
  --predictor_hidden 32 \
  --phase_num_routers 4 \
  --phase_attn_heads 4 \
  --alpha 0.5 \
  --gate_tau 1.0 \
  --gate_loss_weight 0.5 \
  --kb_stride 4 \
  --gate_hidden_dim 128 \
  --max_encode_batch 2048 \
  --retrieval_backend default \
  --normalize_embeddings False \
  --faiss_index ivf_flat \
  --faiss_metric l2 \
  --faiss_nlist 4096 \
  --faiss_nprobe 16 \
  --faiss_pq_m 64 \
  --faiss_pq_bits 8 \
  --retrieval_cache_dir ./cache/retrieval \
  --candidate_weight_tau 0.1

############################################
# 2. xLSTMMixer
############################################
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id xLSTMMixer_Traffic_sl${SEQ_LEN}_pl${PRED_LEN} \
  --model xLSTMMixer \
  --data custom \
  --root_path ${ROOT}/ \
  --data_path ${DATA_FILE} \
  --features M \
  --target OT \
  --freq h \
  --log_root ${LOG_ROOT} \
  --seq_len ${SEQ_LEN} \
  --label_len ${LABEL_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN} \
  --dec_in ${ENC_IN} \
  --c_out ${ENC_IN} \
  --d_model 256 \
  --e_layers 1 \
  --d_layers 1 \
  --n_heads 8 \
  --d_ff 512 \
  --moving_avg 25 \
  --factor 1 \
  --dropout 0.1 \
  --embed timeF \
  --activation gelu \
  --channel_independence 1 \
  --decomp_method moving_avg \
  --use_norm 1 \
  --down_sampling_layers 0 \
  --down_sampling_window 1 \
  --down_sampling_method None \
  --seg_len 48 \
  --n_period 3 \
  --topm 20 \
  --topk 20 \
  --use_revin \
  --no-revin_affine \
  --revin_eps 1e-5 \
  --xlstm_embedding_dim 256 \
  --num_mem_tokens 0 \
  --num_tokens_per_variate 1 \
  --xlstm_dropout 0.1 \
  --xlstm_conv1d_kernel_size 0 \
  --xlstm_num_heads 8 \
  --xlstm_num_blocks 1 \
  --backcast \
  --packing 1 \
  --backbone nlinear \
  --ablation_mode full \
  --train_epochs ${EPOCHS} \
  --batch_size ${BATCH} \
  --patience 10 \
  --learning_rate ${LR} \
  --itr 1 \
  --num_workers 4 \
  --des traffic_xlstm \
  --loss MSE \
  --lradj none \
  --p_hidden_dims 128 128 \
  --p_hidden_layers 2 \
  --augmentation_ratio 0 \
  --seed 0 \
  --use_dtw False \
  --no-use_amp \
  --gpu_auto \
  --no-strict_physical_device \
  --period_len 24 \
  --basis_num 8 \
  --hidden_dim 192 \
  --candidate_weight_tau 0.1 \
  --norm_eps 1e-6 \
  --norm_per_channel 1 \
  --grad_to_reranker 1 \
  --rho 0.2 \
  --tau_m 1.0 \
  --tau_s 1.0 \
  --lambda_rerank 0.5 \
  --share_towers \
  --tower_dropout 0.0 \
  --fusion_hidden 1024 \
  --fusion_dropout 0.0 \
  --latent_dim 128 \
  --phase_layers 1 \
  --phase_encoder_hidden 16 \
  --predictor_hidden 32 \
  --phase_num_routers 4 \
  --phase_attn_heads 4 \
  --alpha 0.5 \
  --gate_tau 1.0 \
  --gate_loss_weight 0.5 \
  --kb_stride 4 \
  --gate_hidden_dim 128 \
  --max_encode_batch 2048 \
  --retrieval_backend default \
  --normalize_embeddings False \
  --faiss_index ivf_flat \
  --faiss_metric l2 \
  --faiss_nlist 4096 \
  --faiss_nprobe 16 \
  --faiss_pq_m 64 \
  --faiss_pq_bits 8 \
  --retrieval_cache_dir ./cache/retrieval \
  --candidate_weight_tau 0.1

############################################
# 3. CycleNet
############################################
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id CycleNet_Traffic_sl${SEQ_LEN}_pl${PRED_LEN} \
  --model CycleNet \
  --data custom \
  --root_path ${ROOT}/ \
  --data_path ${DATA_FILE} \
  --features M \
  --target OT \
  --freq h \
  --log_root ${LOG_ROOT} \
  --seq_len ${SEQ_LEN} \
  --label_len ${LABEL_LEN} \
  --pred_len ${PRED_LEN} \
  --enc_in ${ENC_IN} \
  --dec_in ${ENC_IN} \
  --c_out ${ENC_IN} \
  --d_model 64 \
  --e_layers 1 \
  --d_layers 1 \
  --n_heads 2 \
  --d_ff 128 \
  --moving_avg 25 \
  --factor 1 \
  --dropout 0.1 \
  --embed timeF \
  --activation gelu \
  --channel_independence 1 \
  --decomp_method moving_avg \
  --use_norm 1 \
  --down_sampling_layers 0 \
  --down_sampling_window 1 \
  --down_sampling_method None \
  --seg_len 48 \
  --n_period 3 \
  --topm 20 \
  --topk 20 \
  --cycle 168 \
  --model_type mlp \
  --use_revin \
  --no-revin_affine \
  --revin_eps 1e-5 \
  --train_epochs ${EPOCHS} \
  --batch_size ${BATCH} \
  --patience 10 \
  --learning_rate ${LR} \
  --itr 1 \
  --num_workers 4 \
  --des traffic_cyclenet \
  --loss MSE \
  --lradj none \
  --p_hidden_dims 128 128 \
  --p_hidden_layers 2 \
  --augmentation_ratio 0 \
  --seed 0 \
  --use_dtw False \
  --no-use_amp \
  --gpu_auto \
  --no-strict_physical_device \
  --period_len 24 \
  --basis_num 8 \
  --hidden_dim 192 \
  --candidate_weight_tau 0.1 \
  --norm_eps 1e-6 \
  --norm_per_channel 1 \
  --grad_to_reranker 1 \
  --rho 0.2 \
  --tau_m 1.0 \
  --tau_s 1.0 \
  --lambda_rerank 0.5 \
  --share_towers \
  --tower_dropout 0.0 \
  --fusion_hidden 1024 \
  --fusion_dropout 0.0 \
  --latent_dim 128 \
  --phase_layers 1 \
  --phase_encoder_hidden 16 \
  --predictor_hidden 32 \
  --phase_num_routers 4 \
  --phase_attn_heads 4 \
  --alpha 0.5 \
  --gate_tau 1.0 \
  --gate_loss_weight 0.5 \
  --kb_stride 4 \
  --gate_hidden_dim 128 \
  --max_encode_batch 2048 \
  --retrieval_backend default \
  --normalize_embeddings False \
  --faiss_index ivf_flat \
  --faiss_metric l2 \
  --faiss_nlist 4096 \
  --faiss_nprobe 16 \
  --faiss_pq_m 64 \
  --faiss_pq_bits 8 \
  --retrieval_cache_dir ./cache/retrieval \
  --candidate_weight_tau 0.1

# 使用示例：仅运行某一模型（例如 xLSTMMixer）
# bash scripts/test_models_traffic_192_96.sh 2>&1 | tee run_log.txt
