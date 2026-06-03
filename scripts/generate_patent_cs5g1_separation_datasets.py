import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm


SOI_TYPE_ID = {
    "bpsk": 0,
    "qpsk": 1,
}


def list_modulation_files(root_dir, modulation):
    files = sorted(glob.glob(os.path.join(root_dir, f"{modulation}_sig_*.npy")))
    if not files:
        raise FileNotFoundError(f"No {modulation} files found in {root_dir}")
    return files


def repeat_modulation_items(files, modulation, count):
    return [(files[idx % len(files)], modulation) for idx in range(count)]


def reset_dir(path, overwrite):
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def window_start(full_length, window_length, sync_by, rng):
    max_start = full_length - window_length
    if max_start < 0:
        raise ValueError(f"Cannot crop {window_length} samples from length {full_length}")
    return int(rng.integers(0, max_start // sync_by + 1) * sync_by)


def choose_window(signal, signal_length, sync_by, rng):
    offset = window_start(signal.shape[0], signal_length, sync_by, rng)
    return signal[offset:offset + signal_length], offset


def load_complex(path):
    signal = np.load(path)
    if not np.iscomplexobj(signal):
        signal = signal[..., 0] + 1j * signal[..., 1]
    return signal.astype(np.complex64, copy=False)


def mix(soi, interference, sinr_db, use_rand_phase, rng):
    coeff = 10 ** (-0.5 * sinr_db / 10)
    if use_rand_phase:
        coeff *= np.exp(1j * 2 * np.pi * rng.random())
    return (soi + coeff * interference).astype(np.complex64)


def write_mixture_file(
    output_path,
    soi_path,
    interference_path,
    soi_type,
    signal_length,
    sync_by,
    sinr_db,
    use_rand_phase,
    rng,
):
    soi_full = load_complex(soi_path)
    interference_full = load_complex(interference_path)
    soi, offset = choose_window(soi_full, signal_length, sync_by, rng)
    interference, _ = choose_window(interference_full, signal_length, sync_by, rng)
    mixture = mix(soi, interference, sinr_db, use_rand_phase, rng)
    np.save(
        output_path,
        {
            "sample_mix": mixture,
            "sample_soi": soi.astype(np.complex64, copy=False),
            "offset": offset,
            "soi_type_id": SOI_TYPE_ID[soi_type],
        },
    )


def write_flat_dataset(
    output_dir,
    soi_items,
    interference_files,
    signal_length,
    sync_by,
    sinr_lo,
    sinr_hi,
    use_rand_phase,
    rng,
):
    output_dir = Path(output_dir)
    for idx, (soi_path, soi_type) in enumerate(tqdm(soi_items, desc=str(output_dir))):
        sinr_db = float(rng.uniform(sinr_lo, sinr_hi))
        interference_path = interference_files[idx % len(interference_files)]
        output_name = f"{soi_type}_sig_{idx:06d}.npy"
        write_mixture_file(
            output_dir / output_name,
            soi_path,
            interference_path,
            soi_type,
            signal_length,
            sync_by,
            sinr_db,
            use_rand_phase,
            rng,
        )


def write_test_dataset(
    output_dir,
    soi_items,
    interference_files,
    signal_length,
    sync_by,
    sinrs,
    use_rand_phase,
    ber_sync,
    rng,
):
    output_dir = Path(output_dir)
    meta = {
        "sinr": sinrs,
        "signal_length": signal_length,
        "sync_soi_by": sync_by,
        "use_random_phase": use_rand_phase,
        "ber_sync": ber_sync,
        "soi_type_id": SOI_TYPE_ID,
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=4)
        f.write("\n")

    for sinr_id, sinr_db in enumerate(sinrs):
        sinr_dir = output_dir / f"sinr{sinr_id}"
        sinr_dir.mkdir(parents=True, exist_ok=True)
        for idx, (soi_path, soi_type) in enumerate(
            tqdm(soi_items, desc=f"{output_dir.name}/sinr{sinr_id}")
        ):
            interference_path = interference_files[idx % len(interference_files)]
            output_name = f"{soi_type}_sig_{idx:06d}.npy"
            write_mixture_file(
                sinr_dir / output_name,
                soi_path,
                interference_path,
                soi_type,
                signal_length,
                sync_by,
                float(sinr_db),
                use_rand_phase,
                rng,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets/patent/bpsk_qpsk_50_50")
    parser.add_argument("--interference", default="datasets/cs5g1/interference")
    parser.add_argument("--output-dir", default="datasets/patent/bpsk_qpsk_50_50/separation_cs5g1_2560")
    parser.add_argument("--signal-length", type=int, default=2560)
    parser.add_argument("--sync-by", type=int, default=16)
    parser.add_argument("--ber-sync", type=int, default=16)
    parser.add_argument("--val-total", type=int, default=5000)
    parser.add_argument("--test-per-sinr", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.val_total <= 0:
        raise ValueError("--val-total must be positive")
    if args.test_per_sinr <= 0:
        raise ValueError("--test-per-sinr must be positive")

    root = Path(args.root)
    val_root = root / "val"
    output_root = Path(args.output_dir)
    reset_dir(output_root, args.overwrite)

    bpsk_files = list_modulation_files(val_root, "bpsk")
    qpsk_files = list_modulation_files(val_root, "qpsk")
    interference_files = sorted(glob.glob(os.path.join(args.interference, "*.npy")))
    if not interference_files:
        raise FileNotFoundError(f"No interference files found in {args.interference}")

    rng = np.random.default_rng(args.seed)
    bpsk_val_count = args.val_total // 2
    qpsk_val_count = args.val_total - bpsk_val_count
    val_items = repeat_modulation_items(bpsk_files, "bpsk", bpsk_val_count) + repeat_modulation_items(
        qpsk_files, "qpsk", qpsk_val_count
    )

    reset_dir(output_root / "mix_val_2560", overwrite=False)
    write_flat_dataset(
        output_root / "mix_val_2560",
        val_items,
        interference_files,
        args.signal_length,
        args.sync_by,
        sinr_lo=-33.0,
        sinr_hi=3.0,
        use_rand_phase=True,
        rng=rng,
    )

    sinrs = np.linspace(-30.0, 0.0, 11).tolist()
    test_specs = (
        ("test_bpsk_2560", repeat_modulation_items(bpsk_files, "bpsk", args.test_per_sinr)),
        ("test_qpsk_2560", repeat_modulation_items(qpsk_files, "qpsk", args.test_per_sinr)),
    )
    for name, items in test_specs:
        reset_dir(output_root / name, overwrite=False)
        write_test_dataset(
            output_root / name,
            items,
            interference_files,
            args.signal_length,
            args.sync_by,
            sinrs,
            use_rand_phase=True,
            ber_sync=args.ber_sync,
            rng=rng,
        )


if __name__ == "__main__":
    main()
