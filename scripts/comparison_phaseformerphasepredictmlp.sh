#!/bin/bash
set -euo pipefail

python tools/sample_level_model_compare.py \
  --data custom \
  --root_path ./data/weather/ \
  --data_path weather.csv \
  --features M \
  --target OT \
  --freq h \
  --seq_len 192 \
  --label_len 48 \
  --pred_len 96 \
  --batch_size 32 \
  --num_workers 0 \
  --split test \
  --model_a_name xLSTMMixer \
  --model_b_name PhaseFormerPhasePredictMLPGate \
  --dataset_name Weather_192_96 \
  --top_k 10 \
  --exp_a logs/xLSTMMixer/long_term_forecast_15-39-44_xLSTMMixer_custom_xLSTMMixer_Weather_ftM_sl192_ll0_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  --exp_b logs/PhaseFormerPhasePredictMLPGate/long_term_forecast_weather_192_96_phaseformer_PhaseFormer_custom_PhaseFormerPhasePredictMLPGate_Weather_192-96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  --output_dir logs/comparisons/xlstmmixer_vs_phaseformerphasepredictmlpgate_weather_192 \
  --specified_sample_idx 10200 9930
