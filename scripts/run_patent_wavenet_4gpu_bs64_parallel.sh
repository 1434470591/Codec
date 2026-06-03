#!/usr/bin/env bash
set -u

cd /workspace/rf_iclr

mkdir -p logs

run_one() {
  local interference="$1"
  local gpu="$2"
  local config="$3"
  local log="logs/patent_wavenet_${interference}_gpu${gpu}_bs64_$(date -u +%Y%m%d_%H%M%S).log"
  local status="logs/patent_wavenet_${interference}_gpu${gpu}_bs64.status"

  echo "Starting WaveNet ${interference} batch_size=64 on GPU${gpu}; log=${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  LOCAL_RANK=0 \
  DATASETS="${DATASETS:-/workspace/rf_iclr/datasets}" \
  CKPTS="${CKPTS:-/workspace/rf_iclr/ckpts}" \
  WANDB_MODE="${WANDB_MODE:-offline}" \
  conda run -n rf_iclr python main_torchrun.py \
    --trainer=transformer_decoder_torchrun \
    --config="${config}" \
    > "${log}" 2>&1

  local code=$?
  echo "${code}" > "${status}"
  echo "Finished WaveNet ${interference} batch_size=64 on GPU${gpu}; exit=${code}"
  return "${code}"
}

run_one cs2 0 configs/patent_cs2_wavenet_2560_bpsk_qpsk_bs64.py &
pid_cs2=$!
run_one cs3 1 configs/patent_cs3_wavenet_2560_bpsk_qpsk_bs64.py &
pid_cs3=$!
run_one cs5g1 2 configs/patent_cs5g1_wavenet_2560_bpsk_qpsk_bs64.py &
pid_cs5g1=$!
run_one emi 3 configs/patent_emi_wavenet_2560_bpsk_qpsk_bs64.py &
pid_emi=$!

exit_code=0
for pid in "${pid_cs2}" "${pid_cs3}" "${pid_cs5g1}" "${pid_emi}"; do
  if ! wait "${pid}"; then
    exit_code=1
  fi
done

exit "${exit_code}"
