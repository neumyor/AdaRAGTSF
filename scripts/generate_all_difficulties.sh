#!/bin/bash

# Script to generate difficulty files for all experiments in logs/PhaseFormer
# Assumes each experiment directory contains a 'results' folder with the required .npy files

set -e  # Exit on any error

LOG_ROOT="logs/PhaseFormer"
SCRIPT="scripts/generate_difficulty.py"

if [ ! -d "$LOG_ROOT" ]; then
    echo "Error: $LOG_ROOT directory not found."
    exit 1
fi

if [ ! -f "$SCRIPT" ]; then
    echo "Error: $SCRIPT not found."
    exit 1
fi

echo "Generating difficulty files for all experiments in $LOG_ROOT..."

for exp_dir in "$LOG_ROOT"/*/; do
    # Remove trailing slash
    exp_dir="${exp_dir%/}"
    
    # Check if it's a directory and contains 'results'
    if [ -d "$exp_dir/results" ]; then
        exp_name=$(basename "$exp_dir")
        
        # Extract dataset from experiment name
        # Assuming dataset is one of Traffic, ETTm1, Weather in the name
        dataset=""
        if [[ "$exp_name" == *"Traffic"* ]]; then
            dataset="Traffic"
        elif [[ "$exp_name" == *"ETTm1"* ]]; then
            dataset="ETTm1"
        elif [[ "$exp_name" == *"Weather"* ]]; then
            dataset="Weather"
        else
            echo "Warning: Could not determine dataset for $exp_name. Skipping."
            continue
        fi
        
        echo "Processing experiment: $exp_name (dataset: $dataset)"
        
        # Run the Python script
        python "$SCRIPT" \
            --results-dir "$exp_dir/results" \
            --dataset "$dataset" \
            --output-dir "logs/difficulty"
        
        echo "Completed for $exp_name"
    fi
done

echo "All difficulty files generated."