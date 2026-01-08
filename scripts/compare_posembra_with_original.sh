#!/usr/bin/env bash
# Compare DLinear vs. PosEmbRA-DLinear variants across electricity/traffic/weather.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_SCRIPT="$ROOT/tools/compare_experiment_difficulty.py"
SPLIT="${SPLIT:-test}"
METRIC="${METRIC:-mae}"
MODEL_TYPE="${MODEL_TYPE:-PatchTST}"
case "$MODEL_TYPE" in
    DLinear)
        BASE_LABEL="DLinear"
        BASE_DIR="$ROOT/logs/DLinear"
        POSEMBRA_BASE="$ROOT/logs/PosEmbRA_DLinear"
        DEFAULT_OUTPUT="$ROOT/logs/PosEmbRA_DLinear/comparisons"
        ;;
    PatchTST)
        BASE_LABEL="PatchTST"
        BASE_DIR="$ROOT/logs/PatchTST"
        POSEMBRA_BASE="$ROOT/logs/PosEmbRA_PatchTST"
        DEFAULT_OUTPUT="$ROOT/logs/PosEmbRA_PatchTST/comparisons"
        ;;
    *)
        printf 'Unsupported MODEL_TYPE="%s" (expected "DLinear" or "PatchTST").\n' "$MODEL_TYPE" >&2
        exit 1
        ;;
esac

OUTPUT_ROOT="${OUTPUT_ROOT:-$DEFAULT_OUTPUT}"

declare -a DATASETS=("ettm1")
declare -a VARIANTS=("pacf" "full_sequence" "tail_focus")

find_single_subdir() {
    local base_dir="$1"
    if [[ ! -d "$base_dir" ]]; then
        printf 'Missing directory: %s\n' "$base_dir" >&2
        exit 1
    fi
    mapfile -t entries < <(find "$base_dir" -mindepth 1 -maxdepth 1 -type d | sort)
    if (( ${#entries[@]} != 1 )); then
        printf 'Expected exactly 1 experiment under %s, found %d.\n' "$base_dir" "${#entries[@]}" >&2
        exit 1
    fi
    printf '%s\n' "${entries[0]}"
}

find_variant_subdir() {
    local base_dir="$1"
    local variant="$2"
    local pattern="*_${variant}_*"
    if [[ ! -d "$base_dir" ]]; then
        printf 'Missing directory: %s\n' "$base_dir" >&2
        exit 1
    fi
    mapfile -t entries < <(find "$base_dir" -mindepth 1 -maxdepth 1 -type d -name "$pattern" | sort)
    if (( ${#entries[@]} != 1 )); then
        printf 'Expected exactly 1 "%s" experiment under %s, found %d.\n' "$variant" "$base_dir" "${#entries[@]}" >&2
        exit 1
    fi
    printf '%s\n' "${entries[0]}"
}

ensure_file() {
    local path="$1"
    if [[ ! -f "$path" ]]; then
        printf 'Required file missing: %s\n' "$path" >&2
        exit 1
    fi
}

for dataset in "${DATASETS[@]}"; do
    echo "== Dataset: ${dataset} =="
    base_dataset_dir="$BASE_DIR/$dataset"
    base_exp_dir="$(find_single_subdir "$base_dataset_dir")"
    base_results="${base_exp_dir}/results"
    ensure_file "${base_results}/test_pred.npy"
    difficulty_path="${base_exp_dir}/difficulty/${dataset}_${SPLIT}_error_channel_difficulty.npz"
    ensure_file "$difficulty_path"

    for variant in "${VARIANTS[@]}"; do
        pose_dataset_dir="$POSEMBRA_BASE/$dataset"
        pose_exp_dir="$(find_variant_subdir "$pose_dataset_dir" "$variant")"
        pose_results="${pose_exp_dir}/results"
        ensure_file "${pose_results}/test_pred.npy"

        out_dir="${OUTPUT_ROOT}/${dataset}/${variant}"
        plot_name="${dataset}_${variant}_delta_vs_difficulty.png"
        echo "Comparing ${BASE_LABEL} vs PosEmbRA-${variant} for ${dataset}..."
        python "$COMPARE_SCRIPT" \
            --exp-a-dir "$pose_results" \
            --exp-b-dir "$base_results" \
            --exp-a-label "PosEmbRA-${variant}" \
            --exp-b-label "$BASE_LABEL" \
            --difficulty-path "$difficulty_path" \
            --metric "$METRIC" \
            --output-dir "$out_dir" \
            --plot-name "$plot_name"
    done
    echo
done

echo "All comparisons complete. Outputs stored under ${OUTPUT_ROOT}."
