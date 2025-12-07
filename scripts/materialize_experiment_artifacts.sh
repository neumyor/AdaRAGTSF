#!/usr/bin/env bash
# Re-run saved experiments to regenerate prediction .npy files and sample difficulty scores.
#
# This script performs two steps for every experiment directory under logs/:
#   1. Replays run.py in evaluation mode with the original hyper-parameters stored in the
#      experiment checkpoint, ensuring that test/val/train .npy artifacts inside results/ exist.
#   2. Invokes tools/compute_sample_difficulty.py to (re)compute per-sample difficulty arrays.
#
# Optional environment overrides:
#   PYTHON_BIN       - Python executable to use (default: python)
#   LOGS_DIR         - Root directory containing experiment subdirectories (default: ./logs)
#   DIFF_METRIC      - Metric for compute_sample_difficulty (default: mae)
#   DIFF_SPLITS      - Comma-separated splits for difficulty computation (default: train,val,test)
#
# Run inside the activated RAFLib environment, e.g.:
#   PYTHON_BIN=python3 bash scripts/materialize_experiment_artifacts.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS_DIR="${LOGS_DIR:-${REPO_ROOT}/logs}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DIFF_METRIC="${DIFF_METRIC:-mae}"
DIFF_SPLITS="${DIFF_SPLITS:-train,val,test}"

if [[ ! -d "${LOGS_DIR}" ]]; then
    echo "[error] Logs directory not found: ${LOGS_DIR}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
processed=0

TARGET_DIRS=(
    "${LOGS_DIR}/long_term_forecast_13-57-49_PhaseFormer_custom_PhaseFormer_traffic_192_96_ftM_sl192_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0"
    "${LOGS_DIR}/long_term_forecast_13-59-52_PhaseFormer_custom_PhaseFormer_traffic_336_96_ftM_sl336_ll48_pl96_dm16_nh2_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_0"
)

for exp_dir in "${TARGET_DIRS[@]}"; do
    [[ -d "${exp_dir}" ]] || continue
    ckpt_path="${exp_dir}/checkpoints/checkpoint.pth"
    if [[ ! -f "${ckpt_path}" ]]; then
        echo "[skip] $(basename "${exp_dir}") - checkpoint not found"
        continue
    fi

    echo "\n============================================================"
    echo "[run.py] Processing $(basename "${exp_dir}")"

    cli_args=()
    while IFS= read -r arg; do
        [[ -z "${arg}" ]] && continue
        cli_args+=("${arg}")
    done < <("${PYTHON_BIN}" - "${exp_dir}" "${ckpt_path}" <<'PY'
import sys
import argparse
import torch
from run import build_arg_parser

exp_dir = sys.argv[1]
ckpt_path = sys.argv[2]

checkpoint = torch.load(ckpt_path, map_location='cpu')
init_args = checkpoint.get('init_args')
if not isinstance(init_args, dict):
    sys.stderr.write(f"[error] Missing init_args in {ckpt_path}\n")
    sys.exit(1)

parser = build_arg_parser()
skip_fields = {"is_training", "eval_checkpoint", "init_checkpoint", "log_dir", "device"}

def same(lhs, rhs):
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        if len(lhs) != len(rhs):
            return False
        return all(same(l, r) for l, r in zip(lhs, rhs))
    return lhs == rhs

for action in parser._actions:
    dest = action.dest
    if not dest or dest == argparse.SUPPRESS or dest in skip_fields:
        continue
    if dest not in init_args:
        continue
    value = init_args[dest]
    default = action.default
    option_names = action.option_strings
    if not option_names:
        continue

    if isinstance(action, argparse._StoreTrueAction):
        if value:
            print(option_names[0])
        continue
    if isinstance(action, argparse._StoreFalseAction):
        if not value:
            print(option_names[0])
        continue
    if isinstance(action, argparse.BooleanOptionalAction):
        neg = next((opt for opt in option_names if opt.startswith('--no-')), None)
        pos = option_names[0]
        if value and not default:
            print(pos)
        elif (not value) and default:
            print(neg or pos)
        continue

    if value is None or same(value, default):
        continue

    print(option_names[0])
    if action.nargs in (None, '?'):
        print(str(value))
    else:
        seq = value if isinstance(value, (list, tuple)) else [value]
        for item in seq:
            print(str(item))
PY
    )

    cmd=("${PYTHON_BIN}" "run.py" "--is_training" "0" "--eval_checkpoint" "${ckpt_path}" "--log_dir" "${exp_dir}")
    cmd+=("${cli_args[@]}")

    echo "+ ${cmd[*]}"
    "${cmd[@]}"

    results_dir="${exp_dir}/results"
    if [[ ! -d "${results_dir}" ]]; then
        echo "[warn] Results directory missing after run.py: ${results_dir}"
        continue
    fi

    echo "[difficulty] $(basename "${exp_dir}")"
    "${PYTHON_BIN}" tools/compute_sample_difficulty.py \
        --results_dir "${results_dir}" \
        --metric "${DIFF_METRIC}" \
        --splits "${DIFF_SPLITS}" \
        --force \
        --allow-missing

    processed=$((processed + 1))
done

echo "\nComplete. Processed ${processed} experiment(s)."
