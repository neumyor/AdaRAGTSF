#!/bin/bash
set -euo pipefail

# 测试不同local_stat_tail_steps下ConcatRA模型在weather数据集上的预测结果

for tail_steps in 32 64 96 144 192 256 512 720; do
    echo "Running with local_stat_tail_steps=$tail_steps"
    python run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --model ConcatRA \
        --data custom \
        --root_path ./data/weather/ \
        --data_path weather.csv \
        --features M \
        --target OT \
        --freq h \
        --enc_in 21 \
        --dec_in 21 \
        --c_out 21 \
        --seq_len 720 \
        --label_len 48 \
        --pred_len 96 \
        --topk 1 \
        --kb_stride 4 \
        --latent_dim 8 \
        --phase_layers 3 \
        --period_len 24 \
        --phase_encoder_hidden 32 \
        --predictor_hidden 64 \
        --phase_num_routers 8 \
        --phase_attn_heads 1 \
        --train_epochs 13 \
        --batch_size 32 \
        --learning_rate 0.001 \
        --lradj "cosine" \
        --log_root ./logs/ConcatRA_RevINStep/ \
        --des weather_720_96_tail${tail_steps} \
        --concatra_local_stat_tail_steps $tail_steps

done

echo "所有local_stat_tail_steps实验已完成。请在logs/ConcatRA_RevINStep/下查看各实验结果。"
