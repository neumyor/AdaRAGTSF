#!/usr/bin/env bash
set -euo pipefail

# End-to-end pipeline:
# 1) train baseline backbone
# 2) estimate sample difficulty from baseline errors
# 3) train retrieval-enhanced model
# 4) compare baseline vs retrieval on hard subset

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${1:-weather}"  # weather | etth1

if [[ "$DATASET" == "weather" ]]; then
  CFG="configs/difficulty_analysis/weather_difficulty_config.yaml"
elif [[ "$DATASET" == "etth1" ]]; then
  CFG="configs/difficulty_analysis/etth1_difficulty_config.yaml"
else
  echo "Unsupported dataset: $DATASET (expected weather|etth1)" >&2
  exit 1
fi

extract_yaml() {
  local key="$1"
  "$PYTHON_BIN" - "$CFG" "$key" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], 'r', encoding='utf-8'))
keys = sys.argv[2].split('.')
obj = cfg
for k in keys:
    obj = obj[k]
print(obj)
PY
}

BASELINE_CONFIG="$(extract_yaml paths.baseline_config)"
RETRIEVAL_CONFIG="$(extract_yaml paths.retrieval_config)"
DATASET_TAG="$(extract_yaml analysis.dataset_tag)"
DIFF_DIR="$(extract_yaml analysis.difficulty_dir)"
REPORT_DIR="$(extract_yaml analysis.report_dir)"
HARD_THRESHOLD="$(extract_yaml analysis.hard_threshold)"

BASELINE_MODEL_ID="$(extract_yaml analysis.baseline_model_id_key)"
RETRIEVAL_MODEL_ID="$(extract_yaml analysis.retrieval_model_id_key)"

printf '\n[1/4] Train baseline backbone\n'
"$PYTHON_BIN" run.py --config "$BASELINE_CONFIG"

BASELINE_CKPT="${BASELINE_CKPT:-}"
if [[ -z "$BASELINE_CKPT" ]]; then
  BASELINE_CKPT="$(find "$ROOT/logs" -type f -path "*${BASELINE_MODEL_ID}*checkpoints/checkpoint.pth" | sort | tail -n 1)"
fi
if [[ -z "$BASELINE_CKPT" || ! -f "$BASELINE_CKPT" ]]; then
  echo "Failed to locate baseline checkpoint. Set BASELINE_CKPT=/path/to/checkpoint.pth" >&2
  exit 1
fi
printf 'Baseline checkpoint: %s\n' "$BASELINE_CKPT"

printf '\n[2/4] Estimate sample difficulty\n'
"$PYTHON_BIN" tools/difficulty_estimator.py \
  --config "$BASELINE_CONFIG" \
  --checkpoint "$BASELINE_CKPT" \
  --dataset "$DATASET_TAG" \
  --output-dir "$DIFF_DIR" \
  --metric mae \
  --high-threshold "$HARD_THRESHOLD"

printf '\n[3/4] Train retrieval-enhanced model\n'
"$PYTHON_BIN" run.py --config "$RETRIEVAL_CONFIG"

BASELINE_RESULTS="${BASELINE_RESULTS:-}"
if [[ -z "$BASELINE_RESULTS" ]]; then
  BASELINE_RESULTS="$(find "$ROOT/logs" -type d -path "*${BASELINE_MODEL_ID}*results" | sort | tail -n 1)"
fi
RETRIEVAL_RESULTS="${RETRIEVAL_RESULTS:-}"
if [[ -z "$RETRIEVAL_RESULTS" ]]; then
  RETRIEVAL_RESULTS="$(find "$ROOT/logs" -type d -path "*${RETRIEVAL_MODEL_ID}*results" | sort | tail -n 1)"
fi

if [[ -z "$BASELINE_RESULTS" || ! -d "$BASELINE_RESULTS" ]]; then
  echo "Failed to locate baseline results dir. Set BASELINE_RESULTS=/path/to/results" >&2
  exit 1
fi
if [[ -z "$RETRIEVAL_RESULTS" || ! -d "$RETRIEVAL_RESULTS" ]]; then
  echo "Failed to locate retrieval results dir. Set RETRIEVAL_RESULTS=/path/to/results" >&2
  exit 1
fi

mkdir -p "$REPORT_DIR"
DIFF_FILE="$DIFF_DIR/${DATASET_TAG}_test_error_difficulty.npy"
REPORT_JSON="$REPORT_DIR/${DATASET_TAG}_difficulty_analysis.json"

printf '\n[4/4] Run difficulty analysis\n'
"$PYTHON_BIN" exp/exp_difficulty_analysis.py \
  --baseline-results "$BASELINE_RESULTS" \
  --retrieval-results "$RETRIEVAL_RESULTS" \
  --difficulty-file "$DIFF_FILE" \
  --split test \
  --hard-threshold "$HARD_THRESHOLD" \
  --output-json "$REPORT_JSON"

printf '\nDone. Report saved to: %s\n' "$REPORT_JSON"
