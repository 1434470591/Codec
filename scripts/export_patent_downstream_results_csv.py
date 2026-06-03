#!/usr/bin/env python
import argparse
import csv
import math
import os
import sys
from pathlib import Path

# BER helpers import Sionna/TensorFlow; prevent TensorFlow from preallocating
# nearly all GPU memory before PyTorch evaluation starts.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval import eval_ckpt, load_meta  # noqa: E402


INTERFERENCES = ("cs2", "cs3", "cs5g1", "emi")
MODULATIONS = ("bpsk", "qpsk")


def mse_to_msedb(mse):
    return -10.0 * math.log10(max(float(mse), 1e-300))


def ckpt_path(interference, checkpoint_name):
    ckpts_root = Path(os.environ.get("CKPTS", REPO_ROOT / "ckpts"))
    return (
        ckpts_root
        / f"patent_{interference}_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16"
        / checkpoint_name
    )


def dataset_root(interference):
    datasets_root = Path(os.environ.get("DATASETS", REPO_ROOT / "datasets"))
    return datasets_root / "patent" / "bpsk_qpsk_50_50" / f"separation_{interference}_2560"


def iter_results(interferences, batch_size, device, checkpoint_name):
    for interference in interferences:
        checkpoint = ckpt_path(interference, checkpoint_name)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        checkpoint_step = state.get("step", "")

        root = dataset_root(interference)
        for modulation in MODULATIONS:
            dataset_path = root / f"test_{modulation}_2560"
            if not dataset_path.is_dir():
                raise FileNotFoundError(f"Missing dataset: {dataset_path}")

            sinrs = load_meta(str(dataset_path))["sinr"]
            with torch.no_grad():
                mse_list, ber_list = eval_ckpt(
                    str(checkpoint),
                    str(dataset_path),
                    batch_size=batch_size,
                    device=device,
                )

            if len(mse_list) != len(sinrs) or len(ber_list) != len(sinrs):
                raise RuntimeError(
                    f"Unexpected metric length for {interference}/{modulation}: "
                    f"sinr={len(sinrs)}, mse={len(mse_list)}, ber={len(ber_list)}"
                )

            for sinr_db, mse, ber in zip(sinrs, mse_list, ber_list):
                yield {
                    "interference": interference,
                    "modulation": modulation,
                    "sinr_db": sinr_db,
                    "mse": mse,
                    "msedb": mse_to_msedb(mse),
                    "ber": ber,
                    "checkpoint_step": checkpoint_step,
                    "checkpoint_path": str(checkpoint),
                    "dataset_path": str(dataset_path),
                }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint-name", default="model_best_val_loss.pt")
    parser.add_argument(
        "--interference",
        nargs="+",
        choices=INTERFERENCES,
        default=list(INTERFERENCES),
    )
    args = parser.parse_args()

    rows = list(
        iter_results(
            args.interference,
            args.batch_size,
            args.device,
            args.checkpoint_name,
        )
    )
    fieldnames = [
        "interference",
        "modulation",
        "sinr_db",
        "mse",
        "msedb",
        "ber",
        "checkpoint_step",
        "checkpoint_path",
        "dataset_path",
    ]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
