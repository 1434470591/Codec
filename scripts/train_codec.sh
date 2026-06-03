#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONDA_ENV="${CONDA_ENV:-rf_iclr}"
CONFIG_NAME="${CONFIG_NAME:-40k_non_causal}"
MODE="${MODE:-smoke}"
DEVICE="${DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DATASET_ROOT="${DATASET_ROOT:-${DATASETS:-/workspace/rf_iclr/datasets}/qpsk/train}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_FULL_TRAIN="${ALLOW_FULL_TRAIN:-0}"
GPU="${GPU:-0}"

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
    echo "ERROR: MODE must be 'smoke' or 'full'." >&2
    exit 2
fi

if [[ "${DEVICE}" != "cpu" && "${DEVICE}" != "cuda" ]]; then
    echo "ERROR: DEVICE must be 'cpu' or 'cuda'." >&2
    exit 2
fi

cmd=(
    conda run -n "${CONDA_ENV}" python -m quant.train
    --config-name "${CONFIG_NAME}"
    "dataset.root_dir=${DATASET_ROOT}"
    "training.device=${DEVICE}"
    "training.batch_size=${BATCH_SIZE}"
)

if [[ "${MODE}" == "smoke" ]]; then
    cmd+=(
        "training.test_run=True"
        "training.n_epochs=1"
    )
else
    if [[ "${ALLOW_FULL_TRAIN}" != "1" ]]; then
        echo "ERROR: Full codec training requires MODE=full ALLOW_FULL_TRAIN=1." >&2
        exit 2
    fi
    if [[ -n "${N_EPOCHS:-}" ]]; then
        cmd+=("training.n_epochs=${N_EPOCHS}")
    fi
fi

if [[ "${DEVICE}" == "cuda" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU}"
fi

echo "Repository: ${REPO_ROOT}"
echo "Mode: ${MODE}"
echo "Device: ${DEVICE}"
echo "Dataset root: ${DATASET_ROOT}"
echo "Conda env: ${CONDA_ENV}"

printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN=1: command was printed but not executed."
    exit 0
fi

if [[ ! -d "${DATASET_ROOT}" ]]; then
    echo "ERROR: DATASET_ROOT does not exist: ${DATASET_ROOT}" >&2
    echo "Set DATASET_ROOT=/path/to/qpsk/train or DATASETS=/path/to/datasets." >&2
    exit 1
fi

shopt -s nullglob
npy_files=("${DATASET_ROOT}"/*.npy)
shopt -u nullglob
if [[ "${#npy_files[@]}" -eq 0 ]]; then
    echo "ERROR: DATASET_ROOT contains no .npy files: ${DATASET_ROOT}" >&2
    exit 1
fi

mkdir -p runs

if [[ "${DEVICE}" == "cuda" ]]; then
    nvidia-smi
fi

"${cmd[@]}"
