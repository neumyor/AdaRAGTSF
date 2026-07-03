#!/usr/bin/env bash
# Compare a backbone result directory against a retrieval result directory on hard samples.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 5 ]]; then
  cat >&2 <<'USAGE'
Usage:
  scripts/run_hard_sample_report.sh DATASET BASELINE_RESULTS RETRIEVAL_RESULTS DIFFICULTY_FILE OUTPUT_JSON [PERCENTS...]

Example:
  scripts/run_hard_sample_report.sh \
    weather \
    outputs/baseline_weather/results \
    outputs/retrieval_weather/results \
    outputs/difficulty/weather_test_error_difficulty.npy \
    outputs/reports/weather_hard_samples.json \
    10 20 30 40 50
USAGE
  exit 2
fi

DATASET="$1"
BASELINE_RESULTS="$2"
RETRIEVAL_RESULTS="$3"
DIFFICULTY_FILE="$4"
OUTPUT_JSON="$5"
shift 5

PERCENTS=("$@")
if [[ ${#PERCENTS[@]} -eq 0 ]]; then
  PERCENTS=(10 20 30 40 50)
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONPATH="$ROOT" "$PYTHON_BIN" tools/hard_sample_topk_percent_analysis.py \
  --dataset "$DATASET" \
  --baseline-results "$BASELINE_RESULTS" \
  --retrieval-results "$RETRIEVAL_RESULTS" \
  --difficulty-file "$DIFFICULTY_FILE" \
  --output "$OUTPUT_JSON" \
  --percents "${PERCENTS[@]}"
