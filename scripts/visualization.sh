python -u /home/wangjing/RAFLib/tools/viz_lmra.py   --data custom   --root_path /home/wangjing/RAFLib/data/traffic/   --data_path traffic.csv   --features M --target OT   --seq_len 192 --label_len 48 --pred_len 96   --enc_in 862 --dec_in 862 --c_out 862   --hidden_dim 144   --topk 20 --alpha 0.5   --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Traffic_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth   --gpu 0   --viz_split test   --embed raw   --random_seed 0   --tsne_max_points 2000 --samples 10   --log_dir /home/wangjing/RAFLib/logs/lmra_traffic_sl192_pl96
python -u /home/wangjing/RAFLib/tools/viz_lmra.py   --data custom   --root_path /home/wangjing/RAFLib/data/weather/   --data_path weather.csv   --features M --target OT   --seq_len 192 --label_len 48 --pred_len 96   --enc_in 21 --dec_in 21 --c_out 21   --hidden_dim 24   --topk 20 --alpha 0.5   --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth   --gpu 0   --viz_split test   --embed raw   --random_seed 0   --tsne_max_points 2000 --samples 10   --log_dir /home/wangjing/RAFLib/logs/lmra_weather_sl192_pl96
python -u /home/wangjing/RAFLib/tools/viz_lmra.py   --data custom   --root_path /home/wangjing/RAFLib/data/traffic/   --data_path traffic.csv   --features M --target OT   --seq_len 192 --label_len 96 --pred_len 96   --enc_in 862 --dec_in 862 --c_out 862   --hidden_dim 96   --topk 20 --alpha 0.5   --ckpt_path /home/wangjing/RAFLib/logs/pf_traffic_sl192_pl96/checkpoints/checkpoint.pth   --gpu 0   --viz_split test   --random_seed 0   --tsne_max_points 2000 --samples 10   --log_dir /home/wangjing/RAFLib/logs/lmra_pf_traffic_sl192_pl96
python -u /home/wangjing/RAFLib/tools/viz_lmra.py   --data custom   --root_path /home/wangjing/RAFLib/data/weather/   --data_path weather.csv   --features M --target OT   --seq_len 192 --label_len 96 --pred_len 96   --enc_in 21 --dec_in 21 --c_out 21   --hidden_dim 96   --topk 20 --alpha 0.5   --ckpt_path /home/wangjing/RAFLib/logs/pf_weather_sl192_pl96/checkpoints/checkpoint.pth   --gpu 0   --viz_split test   --random_seed 0   --tsne_max_points 2000 --samples 10   --log_dir /home/wangjing/RAFLib/logs/lmra_pf_weather_sl192_pl96

python -u /home/wangjing/RAFLib/tools/viz_lmra.py \
  --model FutureFusionRA \
  --data custom \
  --root_path /home/wangjing/RAFLib/data/weather/ \
  --data_path weather.csv \
  --features M --target OT --freq h \
  --seq_len 192 --label_len 96 --pred_len 96 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --hidden_dim 24 \
  --topk 20 --alpha 0.5 \
  --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth\
  --gpu 0 \
  --log_dir /home/wangjing/RAFLib/logs/lmra_weather_sl192_pl96 \
  --viz_split test --tsne_max_points 2000 --samples 10 --embed raw

python -u /home/wangjing/RAFLib/tools/viz_lmra.py \
  --model LatentMeanRA \
  --data custom \
  --root_path /home/wangjing/RAFLib/data/weather/ \
  --data_path weather.csv \
  --features M --target OT --freq h \
  --seq_len 192 --label_len 96 --pred_len 96 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --hidden_dim 24 \
  --topk 20 --alpha 0.5 \
  --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth\
  --gpu 0 \
  --log_dir /home/wangjing/RAFLib/logs/lmra_weather_sl192_pl96 \
  --viz_split test --tsne_max_points 2000 --samples 10 --embed raw

python -u /home/wangjing/RAFLib/run.py \
--is_training 0 \
--task_name long_term_forecast \
--model_id FutureFusionRA_Weather_192_96 \
--model FutureFusionRA \
--data custom \
--root_path /home/wangjing/RAFLib/data/weather/ \
--data_path weather.csv \
--features M --target OT --freq h \
--seq_len 192 --label_len 48 --pred_len 96 \
--enc_in 21 --dec_in 21 --c_out 21 \
--period_len 24 --basis_num 8 \
--hidden_dim 24 \
--topk 20 \
--ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth \
--log_root /home/wangjing/RAFLib/logs \
--embed timeF \
--num_workers 4 \
--gpu_auto

python -u /home/wangjing/RAFLib/run.py \
  --is_training 1 \
  --task_name long_term_forecast \
  --model_id FutureFusionRA_Weather_192_96 \
  --model FutureFusionRA \
  --data custom \
  --root_path /home/wangjing/RAFLib/data/weather/ \
  --data_path weather.csv \
  --features M --target OT --freq h \
  --seq_len 192 --label_len 48 --pred_len 96 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --hidden_dim 24 \
  --period_len 24 --basis_num 8 \
  --topk 20 \
  --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth


  python -u /home/wangjing/RAFLib/run.py --task_name long_term_forecast   --model_id FutureFusionRA_Weather_192_96   --model FutureFusionRA   --data custom   --root_path /home/wangjing/RAFLib/data/weather/   --data_path weather.csv   --features M --target OT --freq h   --seq_len 192 --label_len 48 --pred_len 96   --enc_in 21 --dec_in 21 --c_out 21   --hidden_dim 24   --period_len 24 --basis_num 8   --topk 10   --ckpt_path /home/wangjing/RAFLib/logs/long_term_forecast_TimeBase_Weather_192_96_TimeBase_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoints/checkpoint.pth  --train_epochs 5 --batch_size 32 --learning_rate 1e-3   --num_workers 4   --gpu_auto --alpha 0.5 --is_training 0  --gate_tau 1.0   --gate_loss_weight 0.5   



  python visualize_sample_comparison.py \
    --task_name long_term_forecast \
    --model_id compare_run \
    --des compare_run \
    --data custom \
    --root_path ./data/traffic/ \
    --data_path traffic.csv \
    --features M \
    --target OT \
    --seq_len 192 \
    --label_len 48 \
    --pred_len 96 \
    --enc_in 30 \
    --dec_in 30 \
    --c_out 30 \
    --topk 1 \
    --concat_norm_mode local_revin \
    --concat_results_dir /home/wangjing/RAFLib/logs/long_term_forecast_15-59-29_ConcatRetrievalRA_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_ConcatRetrievalRA_traffic_192_96_local_revin_0/results \
    --phase_results_dir /home/wangjing/RAFLib/logs/long_term_forecast_16-23-33_PhaseFormer_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_PhaseFormer_traffic_192_96_0/results \
    --output_dir ./test_results/traffic_sample_visuals \
    --model_a_label ConcatRA \
    --model_b_label PhaseFormer \
    --seed 2024 \
    --num_samples 10


python tools/inspect_retrieval_builder.py \
  --task_name long_term_forecast \
  --model_id debug_retrieval \
  --des traffic_debug \
  --data custom \
  --root_path ./data/traffic/ \
  --data_path traffic.csv \
  --features M \
  --target OT \
  --seq_len 192 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --channel_limit 1 \
  --topk 1 \
  --kb_stride 6 \
  --retrieval_cache_dir ./cache/retrieval \
  --inspect_split test \
  --num_samples 5 \
  --plot_channels 0 \
  --neighbor_rank 0 \
  --zscore_metrics \
  --output_dir ./test_results/retrieval_debug_traffic_kb6 \
  --seed 2024

  
python visualize_sample_comparison.py \
    --task_name long_term_forecast \
    --model_id compare_run \
    --des compare_run \
    --data custom \
    --root_path ./data/traffic/ \
    --data_path traffic.csv \
    --features M \
    --target OT \
    --seq_len 192 \
    --label_len 48 \
    --pred_len 96 \
    --enc_in 30 \
    --dec_in 30 \
    --c_out 30 \
    --d_model 16 \
    --n_heads 2 \
    --e_layers 2 \
    --d_layers 1 \
    --d_ff 32 \
    --expand 2 \
    --d_conv 4 \
    --factor 1 \
    --topk 1 \
    --kb_stride 12 \
    --latent_dim 8 \
    --phase_layers 2 \
    --period_len 24 \
    --phase_encoder_hidden 16 \
    --predictor_hidden 32 \
    --phase_num_routers 4 \
    --phase_attn_heads 4 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --concat_norm_mode local_revin \
    --concat_results_dir /home/wangjing/RAFLib/logs/long_term_forecast_18-11-26_ConcatRetrievalRA_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_ConcatRetrievalRA_traffic_192_96_local_revin_0/results \
    --phase_results_dir /home/wangjing/RAFLib/logs/long_term_forecast_16-23-33_PhaseFormer_custom_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_PhaseFormer_traffic_192_96_0/results \
    --output_dir ./test_results/traffic_sample_visuals \
    --model_a_label ConcatRA \
    --model_b_label PhaseFormer \
    --seed 2024 \
    --num_samples 10 \
    --plot_channel 0