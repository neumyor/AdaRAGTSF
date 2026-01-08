#!/usr/bin/env bash
# Generate difficulty artifacts for every dataset/experiment pair under logs/DLinear and logs/PatchTST.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIRS=("$ROOT/logs/DLinear" "$ROOT/logs/PatchTST")

declare -i skipped=0

for base_dir in "${BASE_DIRS[@]}"; do
    if [[ ! -d "$base_dir" ]]; then
        printf 'Skipping missing base dir: %s\n' "$base_dir" >&2
        ((skipped++))
        continue
    fi

    while IFS= read -r -d '' dataset_dir; do
        dataset="$(basename "$dataset_dir")"
        mapfile -t exp_dirs < <(find "$dataset_dir" -mindepth 1 -maxdepth 1 -type d | sort)

        if (( ${#exp_dirs[@]} == 0 )); then
            printf 'No experiment directory under %s\n' "$dataset_dir" >&2
            continue
        fi
        if (( ${#exp_dirs[@]} > 1 )); then
            printf 'Expected 1 experiment under %s but found %d. Skipping.\n' "$dataset_dir" "${#exp_dirs[@]}" >&2
            continue
        fi

        exp_dir="${exp_dirs[0]}"
        results_dir="$exp_dir/results"
        if [[ ! -d "$results_dir" ]]; then
            printf 'Missing results directory: %s\n' "$results_dir" >&2
            continue
        fi

        output_dir="$exp_dir/difficulty"
        printf 'Generating difficulty for %s (dataset %s)\n' "$results_dir" "$dataset"
        python "$ROOT/tools/generate_difficulty.py" \
            --results-dir "$results_dir" \
            --dataset "$dataset" \
            --output-dir "$output_dir"
    done < <(find "$base_dir" -mindepth 1 -maxdepth 1 -type d -print0)
done

printf 'Done. Skipped %d missing base dirs.\n' "$skipped"
