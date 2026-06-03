import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.models.cnn import Autoencoder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot codec reconstruction for a single .npy signal file."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing config and checkpoint.")
    parser.add_argument("--input-file", required=True, help="Path to input .npy signal.")
    parser.add_argument(
        "--checkpoint-name",
        default="model_best.ckpt",
        help="Checkpoint filename inside run-dir.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device.")
    parser.add_argument(
        "--start-pos",
        type=int,
        default=0,
        help="Start position for cropping a signal_length window.",
    )
    parser.add_argument(
        "--zoom-samples",
        type=int,
        default=256,
        help="Number of complex samples to show in the zoomed panels.",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Output PNG path. Defaults to results/<run>_<signal>_reconstruction.png",
    )
    return parser.parse_args()


def load_run_config(run_dir: Path):
    with open(run_dir / "config", "r") as f:
        return yaml.safe_load(f)


def build_model(model_cfg, dataset_cfg, device):
    kwargs = dict(model_cfg)
    kwargs.pop("_target_", None)
    if kwargs.get("signal_length") == "${dataset.signal_length}":
        kwargs["signal_length"] = dataset_cfg["signal_length"]
    model = Autoencoder(**kwargs).to(device)
    return model, kwargs


def prepare_signal(input_file: Path, signal_length: int, start_pos: int):
    signal = np.load(input_file)
    if signal.shape[0] < signal_length:
        raise ValueError(f"Signal too short: {signal.shape[0]} < {signal_length}")
    if start_pos < 0 or start_pos + signal_length > signal.shape[0]:
        raise ValueError(
            f"Invalid start_pos={start_pos} for signal length {signal.shape[0]} and crop {signal_length}"
        )
    signal = signal[start_pos : start_pos + signal_length]
    tensor = torch.view_as_real(torch.from_numpy(signal)).to(torch.float32).reshape(1, 2 * signal_length)
    return tensor


def default_output_path(run_dir: Path, input_file: Path):
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / f"{run_dir.name}_{input_file.stem}_reconstruction.png"


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    input_file = Path(args.input_file)
    config = load_run_config(run_dir)
    signal_length = config["dataset"]["signal_length"]
    checkpoint_path = run_dir / args.checkpoint_name

    device = args.device
    model, _ = build_model(config["model"], config["dataset"], device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    inp = prepare_signal(input_file, signal_length, args.start_pos).to(device)
    with torch.no_grad():
        enc = model.encode(inp)
        out = model.decode(enc)
        mse = torch.mean((out - inp) ** 2).item()

    inp_np = inp[0].detach().cpu().numpy()
    out_np = out[0].detach().cpu().numpy()

    full_real_x = np.arange(0, 2 * signal_length, 2) // 2
    full_imag_x = np.arange(1, 2 * signal_length, 2) // 2
    zoom_limit = min(args.zoom_samples, signal_length)
    zoom_real_x = np.arange(0, 2 * zoom_limit, 2) // 2
    zoom_imag_x = np.arange(1, 2 * zoom_limit, 2) // 2

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(full_real_x, inp_np[0::2], label="signal", linewidth=1.0)
    axes[0, 0].plot(full_real_x, out_np[0::2], label="reconstruction", linewidth=1.0, alpha=0.85)
    axes[0, 0].set_title("Real Part (full window)")
    axes[0, 0].set_xlabel("Complex sample index")
    axes[0, 0].set_ylabel("Value")
    axes[0, 0].legend()

    axes[0, 1].plot(zoom_real_x, inp_np[: 2 * zoom_limit : 2], label="signal", linewidth=1.2)
    axes[0, 1].plot(
        zoom_real_x,
        out_np[: 2 * zoom_limit : 2],
        label="reconstruction",
        linewidth=1.2,
        alpha=0.85,
    )
    axes[0, 1].set_title(f"Real Part (first {zoom_limit} samples)")
    axes[0, 1].set_xlabel("Complex sample index")
    axes[0, 1].set_ylabel("Value")
    axes[0, 1].legend()

    axes[1, 0].plot(full_imag_x, inp_np[1::2], label="signal", linewidth=1.0)
    axes[1, 0].plot(full_imag_x, out_np[1::2], label="reconstruction", linewidth=1.0, alpha=0.85)
    axes[1, 0].set_title("Imag Part (full window)")
    axes[1, 0].set_xlabel("Complex sample index")
    axes[1, 0].set_ylabel("Value")
    axes[1, 0].legend()

    axes[1, 1].plot(zoom_imag_x, inp_np[1 : 2 * zoom_limit : 2], label="signal", linewidth=1.2)
    axes[1, 1].plot(
        zoom_imag_x,
        out_np[1 : 2 * zoom_limit : 2],
        label="reconstruction",
        linewidth=1.2,
        alpha=0.85,
    )
    axes[1, 1].set_title(f"Imag Part (first {zoom_limit} samples)")
    axes[1, 1].set_xlabel("Complex sample index")
    axes[1, 1].set_ylabel("Value")
    axes[1, 1].legend()

    fig.suptitle(
        f"{input_file.name} | crop={args.start_pos}:{args.start_pos + signal_length} | "
        f"tokens={enc.shape[1]} | MSE={mse:.10f}"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = Path(args.output_path) if args.output_path else default_output_path(run_dir, input_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    print(f"input_file={input_file}")
    print(f"checkpoint={checkpoint_path}")
    print(f"device={device}")
    print(f"crop_start={args.start_pos}")
    print(f"signal_length={signal_length}")
    print(f"token_count={enc.shape[1]}")
    print(f"mse={mse:.10f}")
    print(f"output_path={output_path}")


if __name__ == "__main__":
    main()
