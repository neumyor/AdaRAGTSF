#!/usr/bin/env bash
set -euo pipefail
cd /home/wangjing/RAFLib
BASE_RESULTS="logs/long_term_forecast_tsmixer_traffic_192_96_ch30_TSMixer_custom_baseline_tsmixer_traffic_ch30_ftM_sl192_ll96_pl96_0/results"
DIFF_FILE="logs/difficulty/traffic_phaseformer_192_96_ch30/traffic_test_error_difficulty.npy"
run_one(){
 cfg="$1"; tag="$2"
 echo "[$(date '+%F %T')] START train $tag"
 python3 run.py --config "$cfg"
 rid=$(python3 - <<PY
import yaml
c=yaml.safe_load(open('$cfg'))
print(f"logs/long_term_forecast_{c['experiment']['model_id']}_{c['experiment']['model']}_{c['data']['data']}_{c['experiment']['des']}_ft{c['data']['features']}_sl{c['window']['seq_len']}_ll{c['window']['label_len']}_pl{c['window']['pred_len']}_0/results")
PY
)
 python3 tools/hard_sample_topk_percent_analysis.py --dataset traffic --baseline-results "$BASE_RESULTS" --retrieval-results "$rid" --difficulty-file "$DIFF_FILE" --output "logs/hard_sample_analysis/traffic_topk_percent_analysis_tsmixer_${tag}.json" --percents 10 20 30 40 50
 echo "[$(date '+%F %T')] DONE $tag"
}
run_one configs/hard_sample_tuning/traffic_tsmixer_r1_v1_nf_original_lr1e3_ep20.yaml r1_v1
run_one configs/hard_sample_tuning/traffic_tsmixer_r1_v2_nf_soft16_lr1e3_ep20.yaml r1_v2
run_one configs/hard_sample_tuning/traffic_tsmixer_r1_v3_nf_soft64_lr1e3_ep20.yaml r1_v3
run_one configs/hard_sample_tuning/traffic_tsmixer_r1_v4_ic_original_lr1e3_ep20.yaml r1_v4
echo "[$(date '+%F %T')] ITER1_ALL_DONE"
