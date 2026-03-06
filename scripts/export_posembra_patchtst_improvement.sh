#!/usr/bin/env bash
# Generate per-sample improvement JSONL comparing PatchTST baseline vs. PosEmbRA-PatchTST variants.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_SCRIPT="$ROOT/tools/compare_sample_improvement.py"
PATCH_BASE="$ROOT/logs/PatchTST"
POSEMBRA_BASE="$ROOT/logs/PosEmbRA_PatchTST"
OUTPUT_ROOT="$ROOT/logs/PosEmbRA_PatchTST/improvement"
SPLITS=("train" "val" "test")
METRIC="${METRIC:-mse}"

declare -a DATASETS=("ettm1" "electricity" "traffic" "weather")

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

mkdir -p "$OUTPUT_ROOT"

for dataset in "${DATASETS[@]}"; do
    echo "== Dataset: ${dataset} =="
    baseline_dir="$(find_single_subdir "$PATCH_BASE/$dataset")/results"
    ensure_baseline_file="${baseline_dir}/test_pred.npy"
    if [[ ! -f "$ensure_baseline_file" ]]; then
        printf 'Baseline results missing at %s\n' "$baseline_dir" >&2
        exit 1
    fi

    variants=("pacf" "full_sequence" "tail_focus")
    for variant in "${variants[@]}"; do
        pose_dir="$(find_variant_subdir "$POSEMBRA_BASE/$dataset" "$variant")/results"
        if [[ ! -f "${pose_dir}/test_pred.npy" ]]; then
            printf 'Variant results missing at %s\n' "$pose_dir" >&2
            exit 1
        fi
        out_path="$OUTPUT_ROOT/${dataset}_${variant}_improvement.jsonl"
        echo "Exporting improvement labels for ${dataset} | variant=${variant} ..."
        python "$COMPARE_SCRIPT" \
            --exp-a-dir "$pose_dir" \
            --exp-b-dir "$baseline_dir" \
            --splits "${SPLITS[@]}" \
            --metric "$METRIC" \
            --output "$out_path"
    done
    echo
done

echo "All improvement JSONL files saved under ${OUTPUT_ROOT}."
