#!/usr/bin/env bash
set -euo pipefail

cd /workspace/rf_iclr

echo "Waiting for CS3/EMI downstream training sessions to finish..."
while tmux has-session -t patent_cs3_downstream_gpu01 2>/dev/null || \
      tmux has-session -t patent_emi_downstream_gpu23 2>/dev/null; do
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  sleep 300
done

echo "Training sessions finished. Checking final training steps..."
conda run -n rf_iclr python - <<'PY'
import sys
import torch

expected_step = 1_000_000
paths = [
    "ckpts/patent_cs3_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16/model_last.pt",
    "ckpts/patent_emi_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16/model_last.pt",
]
for path in paths:
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = state.get("step")
    print(f"{path}: step={step}")
    if step != expected_step:
        print(f"Expected step {expected_step}, got {step} for {path}", file=sys.stderr)
        sys.exit(2)
PY

echo "Exporting results.csv from best validation checkpoints..."
CUDA_VISIBLE_DEVICES=0 \
DATASETS=/workspace/rf_iclr/datasets \
CKPTS=/workspace/rf_iclr/ckpts \
conda run -n rf_iclr python scripts/export_patent_downstream_results_csv.py --output results.csv

echo "Validating results.csv..."
python - <<'PY'
import csv

rows = list(csv.DictReader(open("results.csv")))
assert len(rows) == 88, len(rows)
assert set(r["interference"] for r in rows) == {"cs2", "cs3", "cs5g1", "emi"}
assert set(r["modulation"] for r in rows) == {"bpsk", "qpsk"}
assert set(float(r["sinr_db"]) for r in rows) == {
    -30.0, -27.0, -24.0, -21.0, -18.0, -15.0, -12.0, -9.0, -6.0, -3.0, 0.0
}
print("results.csv OK")
PY
