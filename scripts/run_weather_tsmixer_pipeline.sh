#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
BACKBONE_CONFIG="configs/weather_tsmixer_192_96.yaml"
CONCAT_CONFIG="configs/weather_concatretrievalra_tsmixer_192_96_kb12.yaml"
DIFF_DIR="./logs/difficulty/weather_tsmixer_192_96"
MODEL_ID_KEY="tsmixer_weather_192_96"

printf '\n[0/2] Train TSMixer backbone\n'
"$PYTHON_BIN" run.py --config "$BACKBONE_CONFIG"

CKPT_PATH="${CKPT_PATH:-}"
if [[ -z "$CKPT_PATH" ]]; then
  CKPT_PATH="$(find "$ROOT/logs" -type f -path "*${MODEL_ID_KEY}*checkpoints/checkpoint.pth" | sort | tail -n 1)"
fi
if [[ -z "$CKPT_PATH" || ! -f "$CKPT_PATH" ]]; then
  echo "Failed to locate TSMixer checkpoint. You can pass CKPT_PATH=/path/to/checkpoint.pth" >&2
  exit 1
fi
printf 'Using checkpoint: %s\n' "$CKPT_PATH"

printf '\n[1/2] Generate difficulty files\n'
"$PYTHON_BIN" tools/generate_difficulty.py \
  --config "$BACKBONE_CONFIG" \
  --checkpoint "$CKPT_PATH" \
  --dataset weather \
  --output-dir "$DIFF_DIR"

printf '\n[2/2] Train ConcatRetrievalRA + TSMixer\n'
"$PYTHON_BIN" run.py --config "$CONCAT_CONFIG"

printf '\nPipeline completed: TSMixer\n'
