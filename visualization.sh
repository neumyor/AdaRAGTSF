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