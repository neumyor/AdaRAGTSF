#!/bin/bash

# # Weather, retrieval_target=futures
# python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_weather_future --dec_in 21 --c_out 21 --topk 5

# # Weather, retrieval_target=values
# python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_weather_values --dec_in 21 --c_out 21 --topk 5

# # Traffic, retrieval_target=futures
# python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_traffic_future --dec_in 5 --c_out 5 --topk 5

# # Traffic, retrieval_target=values
# python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_traffic_values --dec_in 5 --c_out 5 --topk 5

# # Power spectrum model commands

# # Weather, retrieval_target=futures, power_spectrum
# python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_weather_future_ps --dec_in 21 --c_out 21 --topk 5 --model_type power_spectrum

# # Weather, retrieval_target=values, power_spectrum
# python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_weather_values_ps --dec_in 21 --c_out 21 --topk 5 --model_type power_spectrum

# # Traffic, retrieval_target=futures, power_spectrum
# python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_traffic_future_ps --dec_in 5 --c_out 5 --topk 5 --model_type power_spectrum

# # Traffic, retrieval_target=values, power_spectrum
# python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_traffic_values_ps --dec_in 5 --c_out 5 --topk 5 --model_type power_spectrum

# PhaseFormer model commands

# Weather, retrieval_target=futures, phaseformer
python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_weather_future_pf --dec_in 21 --c_out 21 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_custom_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_Weather_0/checkpoints/checkpoint.pth

# Weather, retrieval_target=values, phaseformer
python analyze_retrieval.py --data custom --root_path ./data/weather/ --data_path weather.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_weather_values_pf --dec_in 21 --c_out 21 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_custom_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_Weather_0/checkpoints/checkpoint.pth

# Traffic, retrieval_target=futures, phaseformer
python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_traffic_future_pf --dec_in 5 --c_out 5 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_custom_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_Traffic_0/checkpoints/checkpoint.pth

# Traffic, retrieval_target=values, phaseformer
python analyze_retrieval.py --data custom --root_path ./data/traffic/ --data_path traffic.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_traffic_values_pf --dec_in 5 --c_out 5 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_custom_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_Traffic_0/checkpoints/checkpoint.pth

# ETTm1 commands

# # ETTm1, retrieval_target=futures, identity
# python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_ettm1_future --dec_in 7 --c_out 7 --topk 5

# # ETTm1, retrieval_target=values, identity
# python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_ettm1_values --dec_in 7 --c_out 7 --topk 5

# # ETTm1, retrieval_target=futures, power_spectrum
# python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_ettm1_future_ps --dec_in 7 --c_out 7 --topk 5 --model_type power_spectrum

# # ETTm1, retrieval_target=values, power_spectrum
# python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_ettm1_values_ps --dec_in 7 --c_out 7 --topk 5 --model_type power_spectrum

# ETTm1, retrieval_target=futures, phaseformer
python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target futures --viz_root ./logs/analysis_ettm1_future_pf --dec_in 7 --c_out 7 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_ETTm1_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_ETTm1_0/checkpoints/checkpoint.pth

# ETTm1, retrieval_target=values, phaseformer
python analyze_retrieval.py --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --channels "[0]" --seq_len 96 --pred_len 96 --retrieval_target values --viz_root ./logs/analysis_ettm1_values_pf --dec_in 7 --c_out 7 --topk 5 --model_type phaseformer --phaseformer_ckpt ./logs/long_term_forecast_temp_PhaseFormer_ETTm1_ftM_sl96_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_PhaseFormer_ETTm1_0/checkpoints/checkpoint.pth