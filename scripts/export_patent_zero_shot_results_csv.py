#!/usr/bin/env python
import argparse
import csv
import gc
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


def default_checkpoint_name(model_kind):
    if model_kind == "cycle_switchcodec_ar":
        return "model_best_val_loss.pt"
    if model_kind == "wavenet":
        return "model_last.pt"
    raise ValueError(f"Unsupported model kind: {model_kind}")


def mse_to_msedb(mse):
    return -10.0 * math.log10(max(float(mse), 1e-300))


def ckpt_path(model_kind, train_interference, checkpoint_name):
    ckpts_root = Path(os.environ.get("CKPTS", REPO_ROOT / "ckpts"))
    if model_kind == "cycle_switchcodec_ar":
        ckpt_dir = f"patent_{train_interference}_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16"
    elif model_kind == "wavenet":
        ckpt_dir = f"patent_{train_interference}_wavenet_2560_bpsk_qpsk_bs64_fp16"
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")
    return ckpts_root / ckpt_dir / checkpoint_name


def dataset_root(test_interference):
    datasets_root = Path(os.environ.get("DATASETS", REPO_ROOT / "datasets"))
    return datasets_root / "patent" / "bpsk_qpsk_50_50" / f"separation_{test_interference}_2560"


def get_cfg_value(obj, key):
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def get_train_batch_size(state):
    cfg = state["cfg"]
    trainer_config = get_cfg_value(cfg, "trainer_config")
    return int(get_cfg_value(trainer_config, "batch_size"))


def is_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return (
        "out of memory" in message
        or "cuda error: out of memory" in message
        or "cublas_status_alloc_failed" in message
        or "cudnn_status_alloc_failed" in message
    )


def cleanup_after_oom(device):
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_start_batch(batch_size_arg, state):
    if batch_size_arg == "train":
        return get_train_batch_size(state)
    try:
        batch_size = int(batch_size_arg)
    except ValueError as exc:
        raise ValueError("--batch-size must be 'train' or a positive integer") from exc
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    return batch_size


def eval_with_retry(checkpoint, dataset_path, start_batch_size, min_batch_size, device):
    batch_size = int(start_batch_size)
    if batch_size < min_batch_size:
        raise ValueError(
            f"start batch size {batch_size} is smaller than min batch size {min_batch_size}"
        )

    while batch_size >= min_batch_size:
        try:
            print(f"Evaluating {dataset_path} with batch_size={batch_size}", flush=True)
            with torch.no_grad():
                mse_list, ber_list = eval_ckpt(
                    str(checkpoint),
                    str(dataset_path),
                    batch_size=batch_size,
                    device=device,
                )
            return mse_list, ber_list, batch_size
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            cleanup_after_oom(device)
            next_batch_size = batch_size // 2
            if next_batch_size < min_batch_size:
                print(
                    f"OOM at batch_size={batch_size}; no retry left below min_batch_size={min_batch_size}",
                    flush=True,
                )
                raise
            print(
                f"OOM at batch_size={batch_size}; retrying with batch_size={next_batch_size}",
                flush=True,
            )
            batch_size = next_batch_size

    raise RuntimeError("unreachable batch-size retry state")


def iter_pairs(train_interferences, test_interferences, include_in_domain):
    for train_interference in train_interferences:
        for test_interference in test_interferences:
            is_zero_shot = train_interference != test_interference
            if not include_in_domain and not is_zero_shot:
                continue
            yield train_interference, test_interference, is_zero_shot


def iter_results(
    model_kind,
    train_interferences,
    test_interferences,
    include_in_domain,
    batch_size_arg,
    min_batch_size,
    device,
    checkpoint_name,
):
    for train_interference, test_interference, is_zero_shot in iter_pairs(
        train_interferences, test_interferences, include_in_domain
    ):
        checkpoint = ckpt_path(model_kind, train_interference, checkpoint_name)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        checkpoint_step = state.get("step", "")
        start_batch_size = resolve_start_batch(batch_size_arg, state)

        root = dataset_root(test_interference)
        for modulation in MODULATIONS:
            dataset_path = root / f"test_{modulation}_2560"
            if not dataset_path.is_dir():
                raise FileNotFoundError(f"Missing dataset: {dataset_path}")

            sinrs = load_meta(str(dataset_path))["sinr"]
            mse_list, ber_list, eval_batch_size = eval_with_retry(
                checkpoint,
                dataset_path,
                start_batch_size,
                min_batch_size,
                device,
            )

            if len(mse_list) != len(sinrs) or len(ber_list) != len(sinrs):
                raise RuntimeError(
                    f"Unexpected metric length for {train_interference}->{test_interference}/{modulation}: "
                    f"sinr={len(sinrs)}, mse={len(mse_list)}, ber={len(ber_list)}"
                )

            for sinr_db, mse, ber in zip(sinrs, mse_list, ber_list):
                yield {
                    "model_kind": model_kind,
                    "train_interference": train_interference,
                    "test_interference": test_interference,
                    "modulation": modulation,
                    "sinr_db": sinr_db,
                    "mse": mse,
                    "msedb": mse_to_msedb(mse),
                    "ber": ber,
                    "eval_batch_size": eval_batch_size,
                    "checkpoint_step": checkpoint_step,
                    "checkpoint_path": str(checkpoint),
                    "dataset_path": str(dataset_path),
                    "is_zero_shot": is_zero_shot,
                }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-kind",
        choices=("cycle_switchcodec_ar", "wavenet"),
        required=True,
    )
    parser.add_argument(
        "--train-interference",
        nargs="+",
        choices=INTERFERENCES,
        default=list(INTERFERENCES),
    )
    parser.add_argument(
        "--test-interference",
        nargs="+",
        choices=INTERFERENCES,
        default=list(INTERFERENCES),
    )
    parser.add_argument("--include-in-domain", action="store_true")
    parser.add_argument("--batch-size", default="train")
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoint-name",
        default=None,
        help="Checkpoint filename. Defaults to best for CycleSwitch+AR and last for WaveNet.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.min_batch_size < 1:
        raise ValueError("--min-batch-size must be >= 1")

    checkpoint_name = args.checkpoint_name or default_checkpoint_name(args.model_kind)

    rows = list(
        iter_results(
            args.model_kind,
            args.train_interference,
            args.test_interference,
            args.include_in_domain,
            args.batch_size,
            args.min_batch_size,
            args.device,
            checkpoint_name,
        )
    )

    fieldnames = [
        "model_kind",
        "train_interference",
        "test_interference",
        "modulation",
        "sinr_db",
        "mse",
        "msedb",
        "ber",
        "eval_batch_size",
        "checkpoint_step",
        "checkpoint_path",
        "dataset_path",
        "is_zero_shot",
    ]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
