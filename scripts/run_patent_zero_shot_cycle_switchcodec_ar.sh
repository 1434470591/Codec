#!/usr/bin/env bash
set -euo pipefail

cd /workspace/rf_iclr

OUTPUT="${OUTPUT:-results_zero_shot_cycle_switchcodec_ar.csv}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
DATASETS="${DATASETS:-/workspace/rf_iclr/datasets}" \
CKPTS="${CKPTS:-/workspace/rf_iclr/ckpts}" \
conda run -n rf_iclr python scripts/export_patent_zero_shot_results_csv.py \
  --model-kind cycle_switchcodec_ar \
  --train-interference cs2 cs3 cs5g1 emi \
  --test-interference cs2 cs3 cs5g1 emi \
  --checkpoint-name model_best_val_loss.pt \
  --batch-size train \
  --min-batch-size 1 \
  --device cuda \
  --output "${OUTPUT}" \
  "$@"
