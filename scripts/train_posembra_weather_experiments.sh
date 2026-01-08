#!/bin/bash
set -euo pipefail

# Batch runner for PosEmbRA weather experiments.
# Strategy mapping:
#   策略A: hist_norm_align (历史归一化 + 邻居归一化均值 + 平移对齐历史末步)
#   策略B: hist_norm_concat (历史归一化 + 邻居归一化均值直接拼接)
#   策略C: hist_raw_fut_match_hist (历史不归一化，邻居按历史均值方差放缩)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

BASE_ARGS=(
  --task_name long_term_forecast
  --is_training 1 
  --model PosEmbRA
  --data custom
  --root_path ./data/weather/
  --data_path weather.csv
  --features M
  --target OT
  --freq h
  --enc_in 21
  --dec_in 21
  --c_out 21
  --seq_len 192
  --label_len 48
  --pred_len 96
  --kb_stride 4
  --latent_dim 8
  --phase_layers 3
  --period_len 24
  --phase_encoder_hidden 32
  --predictor_hidden 64
  --phase_num_routers 8
  --phase_attn_heads 1
  --train_epochs 10
  --batch_size 32
  --learning_rate 0.001
  --log_root ./logs/PosEmbRA_ablation/
)

run_exp() {
  local exp_id="$1"; shift
  echo "=== Running ${exp_id} ==="
  python run.py "${BASE_ARGS[@]}" "$@"
}

# Exp 1 (Base): Nearby + 策略A + topk_mean=5 + Learnable + no-ref=0.0
# run_exp "exp1_base" \
#   --des weather_192_96_exp1_base \
#   --topk 5 \
#   --use_topk_mean 5 \
#   --use_nearby_encoder \
#   --norm_strategy hist_norm_align \
#   --seg_embed_type learnable \
#   --no_reference_ratio 0.0

# Exp 1b : Base + 无位置编码
run_exp "exp1b_none" \
  --des weather_192_96_exp1b_no_pos \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder \
  --norm_strategy hist_norm_align \
  --seg_embed_type none \
  --no_reference_ratio 0.0

# # Exp 2: Identity + 策略A
run_exp "exp2_identity" \
  --des weather_192_96_exp2_identity \
  --topk 5 \
  --use_topk_mean 5 \
  --no-use_nearby_encoder \
  --norm_strategy hist_norm_align \
  --seg_embed_type learnable \
  --no_reference_ratio 0.0

# Exp 3: Nearby + 策略B
run_exp "exp3_normB" \
  --des weather_192_96_exp3_normB \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_concat \
  --seg_embed_type learnable \
  --no_reference_ratio 0.0

# Exp 4: Nearby + 策略C
run_exp "exp4_normC" \
  --des weather_192_96_exp4_normC \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder  \
  --norm_strategy hist_raw_fut_match_hist \
  --seg_embed_type learnable \
  --no_reference_ratio 0.0

# Exp 5a: Fusion with 1 neighbor (topk_mean=1, retrieval topk=5)
run_exp "exp5a_topk1" \
  --des weather_192_96_exp5a_topk1 \
  --topk 5 \
  --use_topk_mean 1 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_align \
  --seg_embed_type learnable \
  --no_reference_ratio 0.0

# Exp 5b: Fusion with 10 neighbors (topk_mean=10 requires retrieval topk=10)
run_exp "exp5b_topk10" \
  --des weather_192_96_exp5b_topk10 \
  --topk 10 \
  --use_topk_mean 10 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_align \
  --seg_embed_type learnable \
  --no_reference_ratio 0.0

# Exp 6: Embedding fixed
run_exp "exp6_fixed_embed" \
  --des weather_192_96_exp6_fixed_embed \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_align \
  --seg_embed_type fixed \
  --no_reference_ratio 0.0

# Exp 7: Robustness with no-reference ratio
run_exp "exp7_no_ref" \
  --des weather_192_96_exp7_no_ref \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_align \
  --seg_embed_type learnable \
  --no_reference_ratio 0.2

# Exp 8: Combine strategies B + robustness
run_exp "exp8_best_comb" \
  --des weather_192_96_exp8_best_comb \
  --topk 5 \
  --use_topk_mean 5 \
  --use_nearby_encoder  \
  --norm_strategy hist_norm_concat \
  --seg_embed_type learnable \
  --no_reference_ratio 0.2