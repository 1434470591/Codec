import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rfcutils2 as rfcutils


def ensure_output_dir(path: Path, overwrite: bool):
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{path} exists and is not empty; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def to_complex64(signal):
    if hasattr(signal, "numpy"):
        signal = signal.numpy()
    return np.asarray(signal).astype(np.complex64)


def generate_split(output_dir: Path, total_count: int, signal_length: int, batch_size: int):
    if total_count % 2 != 0:
        raise ValueError("total_count must be even to generate a 50/50 BPSK/QPSK split")
    if signal_length % rfcutils.samples_per_symbol != 0:
        raise ValueError("signal_length must be divisible by samples_per_symbol")

    count_per_mod = total_count // 2
    num_symbols = signal_length // rfcutils.samples_per_symbol

    for mod_name, generator in (
        ("bpsk", rfcutils.generate_bpsk_signal),
        ("qpsk", rfcutils.generate_qpsk_signal),
    ):
        written = 0
        with tqdm(total=count_per_mod, desc=f"{output_dir.name}/{mod_name}") as pbar:
            while written < count_per_mod:
                cur_batch = min(batch_size, count_per_mod - written)
                signals, _, _, _ = generator(cur_batch, num_symbols)
                signals = to_complex64(signals)
                if signals.shape[1] != signal_length:
                    raise RuntimeError(f"Expected length {signal_length}, got {signals.shape[1]}")
                for idx in range(cur_batch):
                    np.save(output_dir / f"{mod_name}_sig_{written + idx:06d}.npy", signals[idx])
                written += cur_batch
                pbar.update(cur_batch)


def main():
    parser = argparse.ArgumentParser(description="Generate 50/50 single-carrier BPSK/QPSK codec data.")
    parser.add_argument("--output-root", default="datasets/patent/bpsk_qpsk_50_50")
    parser.add_argument("--train-count", type=int, default=95000)
    parser.add_argument("--val-count", type=int, default=5000)
    parser.add_argument("--signal-length", type=int, default=40960)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    output_root = Path(args.output_root)
    train_dir = output_root / "train"
    val_dir = output_root / "val"
    ensure_output_dir(train_dir, args.overwrite)
    ensure_output_dir(val_dir, args.overwrite)

    generate_split(train_dir, args.train_count, args.signal_length, args.batch_size)
    generate_split(val_dir, args.val_count, args.signal_length, args.batch_size)

    print(f"Generated train={args.train_count} val={args.val_count} under {output_root}")


if __name__ == "__main__":
    main()
