
# python tools/sample_level_model_compare.py \
#   --data custom \
#   --root_path ./data/weather/ \
#   --data_path weather.csv \
#   --features M \
#   --target OT \
#   --freq h \
#   --seq_len 192 \
#   --label_len 48 \
#   --pred_len 96 \
#   --batch_size 32 \
#   --num_workers 0 \
#   --split test \
#   --model_a_name CycleNet \
#   --model_b_name PhaseFormer \
#   --dataset_name Weather_192_96 \
#   --top_k 10 \
#   --exp_a logs/CycleNet/long_term_forecast_weather_192_96_CycleNet_custom_CycleNet_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
#   --exp_b logs/PhaseFormer/long_term_forecast_weather_192_96_phaseformer_PhaseFormer_custom_PhaseFormer_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
#   --output_dir logs/comparisons/cyclenet_vs_phaseformer_weather_192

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
  --model_b_name PhaseFormerRes \
  --dataset_name Weather_192_96 \
  --top_k 10 \
  --exp_a logs/xLSTMMixer/long_term_forecast_15-39-44_xLSTMMixer_custom_xLSTMMixer_Weather_ftM_sl192_ll0_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  --exp_b logs/PhaseFormerRes/long_term_forecast_weather_720_96_phaseformer_PhaseFormer_custom_PhaseFormerRes_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  --output_dir logs/comparisons/xlstmmixer_vs_phaseformerres_weather_192

  # python tools/sample_level_model_compare.py \
  # --data custom \
  # --root_path ./data/weather/ \
  # --data_path weather.csv \
  # --features M \
  # --target OT \
  # --freq h \
  # --seq_len 192 \
  # --label_len 48 \
  # --pred_len 96 \
  # --batch_size 32 \
  # --num_workers 0 \
  # --split test \
  # --model_a_name CycleNet \
  # --model_b_name ConcatRetrievalRA \
  # --dataset_name Weather_192_96 \
  # --top_k 20 \
  # --exp_a logs/CycleNet/long_term_forecast_weather_192_96_CycleNet_custom_CycleNet_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --exp_b logs/ConcatRA_HardGate_weather/long_term_forecast_19-47-52_ConcatRetrievalRA_custom_ConcatRetrievalRA_weather_192_96_local_revin_difficulty-hard-gate_0.7_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --output_dir logs/comparisons/cyclenet_vs_concatra_weather_192

  # python tools/sample_level_model_compare.py \
  # --data custom \
  # --root_path ./data/weather/ \
  # --data_path weather.csv \
  # --features M \
  # --target OT \
  # --freq h \
  # --seq_len 192 \
  # --label_len 48 \
  # --pred_len 96 \
  # --batch_size 32 \
  # --num_workers 0 \
  # --split test \
  # --model_a_name xLSTMMixer \
  # --model_b_name ConcatRetrievalRA \
  # --dataset_name Weather_192_96 \
  # --top_k 5 \
  # --exp_a logs/xLSTMMixer/long_term_forecast_15-39-44_xLSTMMixer_custom_xLSTMMixer_Weather_ftM_sl192_ll0_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --exp_b logs/long_term_forecast_14-46-37_ConcatRetrievalRA_custom_ConcatRetrievalRA_weather_192_96_local_revin_difficulty-hard-gate_0.7_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --output_dir logs/comparisons/4_nearby_xlstmmixer_vs_concatra_weather_192 \
  # --difficulty_npy /home/wangjing/RAFLib/logs/difficulty/Weather_test_phaseformer_difficulty.npy \
  # --specified_sample_idx 10050 10080 10320 6870


  # python tools/sample_level_model_compare.py \
  # --data custom \
  # --root_path ./data/weather/ \
  # --data_path weather.csv \
  # --features M \
  # --target OT \
  # --freq h \
  # --seq_len 192 \
  # --label_len 48 \
  # --pred_len 96 \
  # --batch_size 32 \
  # --num_workers 0 \
  # --split test \
  # --model_a_name ConcatRetrievalRA \
  # --model_b_name PhaseFormer \
  # --dataset_name Weather_192_96 \
  # --top_k 10 \
  # --exp_a logs/ConcatRA_HardGate_weather/long_term_forecast_19-47-52_ConcatRetrievalRA_custom_ConcatRetrievalRA_weather_192_96_local_revin_difficulty-hard-gate_0.7_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --exp_b logs/PhaseFormer/long_term_forecast_weather_192_96_phaseformer_PhaseFormer_custom_PhaseFormer_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --output_dir logs/comparisons/concatra_vs_phaseformer_weather_192 \


  # python tools/sample_level_model_compare.py \
  # --data custom \
  # --root_path ./data/weather/ \
  # --data_path weather.csv \
  # --features M \
  # --target OT \
  # --freq h \
  # --seq_len 192 \
  # --label_len 48 \
  # --pred_len 96 \
  # --batch_size 32 \
  # --num_workers 0 \
  # --split test \
  # --model_a_name CycleNet \
  # --model_b_name xLSTMMixer \
  # --dataset_name Weather_192_96 \
  # --top_k 10 \
  # --exp_a logs/CycleNet/long_term_forecast_weather_192_96_CycleNet_custom_CycleNet_Weather_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --exp_b logs/xLSTMMixer/long_term_forecast_15-39-44_xLSTMMixer_custom_xLSTMMixer_Weather_ftM_sl192_ll0_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0 \
  # --output_dir logs/comparisons/cyclenet_vs_xlstmmixer_weather_192