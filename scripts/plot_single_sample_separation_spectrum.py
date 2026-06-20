#!/usr/bin/env python
"""Run single-sample CycleSwitch+AR inference and plot four aligned spectra."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

# BER helpers import TensorFlow/Sionna; prevent TensorFlow from preallocating GPU memory.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from ml_collections import ConfigDict
from matplotlib import font_manager


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import init_model  # noqa: E402
from rfcutils2.ber import compute_ber  # noqa: E402
from utils.inference import generate  # noqa: E402


INTERFERENCES = ("cs2", "cs3", "cs5g1")
MODULATIONS = ("bpsk", "qpsk")
BER_FLOOR = 1e-5
DISPLAY_FREQUENCY_LIMIT = 2.0
DEFAULT_FREQUENCY_ZOOM_HALF_WIDTH = 0.15
CHINESE_FONT_CANDIDATES = ("Noto Serif CJK JP", "Noto Serif CJK SC")
LATIN_FONT_CANDIDATES = ("Liberation Serif", "Times New Roman", "Times")


def configure_chinese_matplotlib():
    """Configure serif CJK/Latin fonts and embed them as TrueType in PDFs."""
    chinese_font = None
    for font_name in CHINESE_FONT_CANDIDATES:
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        chinese_font = font_name
        break
    if chinese_font is None:
        raise RuntimeError(
            "未检测到 Noto Serif CJK 中文字体，请先安装 fonts-noto-cjk 并刷新字体缓存。"
        )

    latin_font = None
    for font_name in LATIN_FONT_CANDIDATES:
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        latin_font = font_name
        break
    if latin_font is None:
        raise RuntimeError(
            "未检测到 Times 风格英文字体，请先安装 Liberation Serif 或 Times New Roman。"
        )

    matplotlib.rcParams.update(
        {
            "font.family": [latin_font, chinese_font],
            "font.serif": [latin_font, chinese_font],
            "font.sans-serif": [chinese_font, latin_font],
            "mathtext.fontset": "custom",
            "mathtext.rm": latin_font,
            "mathtext.it": f"{latin_font}:italic",
            "mathtext.bf": f"{latin_font}:bold",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return f"{chinese_font} + {latin_font}"


CHINESE_FONT_NAME = configure_chinese_matplotlib()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot mixture, supervised SOI, interference, and separated spectra."
    )
    parser.add_argument("--interference", choices=INTERFERENCES, default="cs5g1")
    parser.add_argument("--modulation", choices=MODULATIONS, default="qpsk")
    parser.add_argument("--sinr-db", type=float, default=0.0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Downstream CycleSwitch+AR checkpoint. Defaults to the matching best checkpoint.",
    )
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--output",
        default=None,
        help="Output PDF path. Defaults to patent/output/04_result_plots/.",
    )
    parser.add_argument(
        "--nfft",
        type=int,
        default=None,
        help="FFT length. Defaults to the next power of two at least as large as the signal.",
    )
    parser.add_argument(
        "--frequency-zoom-half-width",
        type=float,
        default=DEFAULT_FREQUENCY_ZOOM_HALF_WIDTH,
        help="Normalized center-band half-width mapped onto the displayed -2 to 2 range.",
    )
    return parser.parse_args()


def default_checkpoint(interference):
    return (
        REPO_ROOT
        / "ckpts"
        / f"patent_{interference}_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16"
        / "model_best_val_loss.pt"
    )


def default_output(interference, modulation, sinr_db, sample_index):
    sinr_label = f"minus{abs(int(sinr_db))}" if sinr_db < 0 else f"plus{int(sinr_db)}"
    return (
        REPO_ROOT
        / "patent"
        / "output"
        / "04_result_plots"
        / (
            f"{interference}_{modulation}_sinr_{sinr_label}_"
            f"sample{sample_index:06d}_four_spectra.pdf"
        )
    )


def dataset_root(interference, modulation):
    return (
        REPO_ROOT
        / "datasets"
        / "patent"
        / "bpsk_qpsk_50_50"
        / f"separation_{interference}_2560"
        / f"test_{modulation}_2560"
    )


def resolve_sample(interference, modulation, sinr_db, sample_index):
    root = dataset_root(interference, modulation)
    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {meta_path}")

    with meta_path.open() as f:
        meta = json.load(f)

    sinrs = np.asarray(meta["sinr"], dtype=np.float64)
    matches = np.flatnonzero(np.isclose(sinrs, sinr_db, rtol=0.0, atol=1e-8))
    if len(matches) != 1:
        raise ValueError(f"SINR {sinr_db:g} dB is not uniquely present in {meta_path}: {sinrs.tolist()}")

    sinr_index = int(matches[0])
    sample_path = root / f"sinr{sinr_index}" / f"{modulation}_sig_{sample_index:06d}.npy"
    if not sample_path.is_file():
        raise FileNotFoundError(f"Missing sample: {sample_path}")
    return sample_path, meta, sinr_index


def load_sample(sample_path):
    record = np.load(sample_path, allow_pickle=True).item()
    required = {"sample_mix", "sample_soi", "offset", "soi_type_id"}
    missing = required.difference(record)
    if missing:
        raise KeyError(f"Sample is missing required fields: {sorted(missing)}")

    mixture = np.asarray(record["sample_mix"])
    target = np.asarray(record["sample_soi"])
    if not np.iscomplexobj(mixture) or not np.iscomplexobj(target):
        raise TypeError("sample_mix and sample_soi must be complex arrays")
    if mixture.ndim != 1 or target.ndim != 1 or mixture.shape != target.shape:
        raise ValueError(
            f"Expected matching one-dimensional signals, got mixture={mixture.shape}, target={target.shape}"
        )
    return record, mixture.astype(np.complex64), target.astype(np.complex64)


def complex_to_stacked(signal, device):
    return torch.view_as_real(torch.from_numpy(signal)).to(torch.float32).unsqueeze(0).to(device)


def stacked_to_complex(signal):
    return torch.view_as_complex(signal.contiguous()).detach().cpu().numpy()[0]


def run_inference(checkpoint, mixture, record, meta, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "cfg" not in state or "model" not in state:
        raise KeyError(f"Checkpoint lacks cfg/model entries: {checkpoint}")

    config = ConfigDict(state["cfg"])
    model = init_model(state, config, device)
    mixture_tensor = complex_to_stacked(mixture, device)
    base_signal_length = int(config.dataset_config[1]["signal_length"])
    if mixture_tensor.shape[1] != base_signal_length:
        raise ValueError(
            f"Sample length {mixture_tensor.shape[1]} does not match model length {base_signal_length}"
        )

    with torch.inference_mode():
        prediction = generate(
            model,
            mixture_tensor,
            config,
            base_signal_length,
            expansion="id",
            beam_k=1,
        ).float()

    if prediction.shape != mixture_tensor.shape:
        raise ValueError(
            f"Unexpected prediction shape {tuple(prediction.shape)}; "
            f"expected {tuple(mixture_tensor.shape)}"
        )

    target_tensor = complex_to_stacked(np.asarray(record["sample_soi"], dtype=np.complex64), device)
    mse = torch.mean((prediction - target_tensor) ** 2).item()
    offsets = torch.tensor([int(record["offset"])], dtype=torch.long, device=device)
    soi_type_id = torch.tensor([int(record["soi_type_id"])], dtype=torch.long, device=device)
    ber = compute_ber(
        prediction,
        target_tensor,
        offsets,
        int(meta["ber_sync"]),
        config.soi_type,
        soi_type_id,
    )
    return stacked_to_complex(prediction), mse, ber, state.get("step")


def power_spectra(signals, nfft):
    signal_length = len(signals[0])
    if any(len(signal) != signal_length for signal in signals):
        raise ValueError("All signals must have the same length")
    if nfft is None:
        nfft = 1 << (signal_length - 1).bit_length()
    if nfft < signal_length:
        raise ValueError(f"nfft={nfft} must be at least the signal length {signal_length}")

    window = np.hanning(signal_length).astype(np.float64)
    window_energy = np.sum(window**2)
    powers = []
    for signal in signals:
        spectrum = np.fft.fftshift(np.fft.fft(signal * window, n=nfft))
        powers.append(np.abs(spectrum) ** 2 / window_energy)

    common_reference = max(float(np.max(power)) for power in powers)
    floor = max(common_reference * 1e-12, np.finfo(np.float64).tiny)
    spectra_db = [10.0 * np.log10(np.maximum(power, floor) / common_reference) for power in powers]
    frequency = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0))
    return frequency, spectra_db


def save_plot(output, frequency, spectra_db, title, metrics, frequency_zoom_half_width):
    if output.suffix.lower() != ".pdf":
        raise ValueError(f"Spectrum output must be a PDF path: {output}")
    if not 0.0 < frequency_zoom_half_width <= 0.5:
        raise ValueError("frequency-zoom-half-width must be in (0, 0.5]")

    labels = ("混合信号", "监督目标信号（SOI）", "干扰信号", "恢复信号")
    colors = ("#666666", "#C62828", "#7B1FA2", "#1976D2")
    global_min = min(float(np.min(spectrum)) for spectrum in spectra_db)
    y_min = max(-100.0, math.floor(global_min / 5.0) * 5.0)
    display_frequency = frequency * (DISPLAY_FREQUENCY_LIMIT / frequency_zoom_half_width)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for axis, spectrum, label, color in zip(axes.flat, spectra_db, labels, colors):
        axis.plot(display_frequency, spectrum, color=color, linewidth=1.0)
        axis.set_title(label)
        axis.set_ylabel("相对功率（dB）")
        axis.set_xlabel("相对频率（中心频段放大）")
        axis.set_xlim(-DISPLAY_FREQUENCY_LIMIT, DISPLAY_FREQUENCY_LIMIT)
        axis.set_xticks((-2.0, -1.0, 0.0, 1.0, 2.0), labels=("-2", "-1", "0", "1", "2"))
        axis.set_ylim(y_min, 3.0)
        axis.grid(True, alpha=0.25)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(fig)


def generate_spectrum_plot(
    interference="cs5g1",
    modulation="bpsk",
    sinr_db=0.0,
    sample_index=0,
    checkpoint=None,
    device="cuda:1",
    output=None,
    nfft=None,
    frequency_zoom_half_width=DEFAULT_FREQUENCY_ZOOM_HALF_WIDTH,
):
    if sample_index < 0:
        raise ValueError("sample-index must be non-negative")

    checkpoint = Path(checkpoint) if checkpoint else default_checkpoint(interference)
    output = (
        Path(output)
        if output
        else default_output(interference, modulation, sinr_db, sample_index)
    )
    if output.suffix.lower() != ".pdf":
        raise ValueError(f"Spectrum output must be a PDF path: {output}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    sample_path, meta, sinr_index = resolve_sample(
        interference, modulation, sinr_db, sample_index
    )
    record, mixture, target = load_sample(sample_path)
    separated, mse, ber, checkpoint_step = run_inference(
        checkpoint, mixture, record, meta, device
    )

    msedb = 10.0 * math.log10(max(mse, np.finfo(np.float64).tiny))
    berdb = 10.0 * math.log10(max(float(ber), BER_FLOOR))
    actual_interference = mixture - target
    actual_sinr_db = 10.0 * math.log10(
        np.mean(np.abs(target) ** 2) / np.mean(np.abs(actual_interference) ** 2)
    )

    frequency, spectra_db = power_spectra(
        (mixture, target, actual_interference, separated),
        nfft,
    )
    metrics = {"mse": mse, "msedb": msedb, "ber": float(ber), "berdb": berdb}
    title = (
        f"{interference.upper()} / {modulation.upper()} / "
        f"标称 SIR={sinr_db:g} dB / 样本 {sample_index:06d}"
    )
    save_plot(output, frequency, spectra_db, title, metrics, frequency_zoom_half_width)

    return {
        "sample_path": sample_path,
        "checkpoint": checkpoint,
        "checkpoint_step": checkpoint_step,
        "device": device,
        "sinr_index": sinr_index,
        "nominal_sinr_db": sinr_db,
        "actual_sample_sinr_db": actual_sinr_db,
        "mixture": mixture,
        "target": target,
        "interference_signal": actual_interference,
        "separated": separated,
        "metrics": metrics,
        "output": output,
    }


def main():
    args = parse_args()
    result = generate_spectrum_plot(
        interference=args.interference,
        modulation=args.modulation,
        sinr_db=args.sinr_db,
        sample_index=args.sample_index,
        checkpoint=args.checkpoint,
        device=args.device,
        output=args.output,
        nfft=args.nfft,
        frequency_zoom_half_width=args.frequency_zoom_half_width,
    )

    metrics = result["metrics"]
    mixture = result["mixture"]
    separated = result["separated"]
    checkpoint = result["checkpoint"]
    output = result["output"]
    sample_path = result["sample_path"]
    print(f"sample_path={sample_path}")
    print(f"checkpoint={checkpoint}")
    print(f"checkpoint_step={result['checkpoint_step']}")
    print(f"device={result['device']}")
    print(f"sinr_index={result['sinr_index']}")
    print(f"nominal_sinr_db={result['nominal_sinr_db']:g}")
    print(f"actual_sample_sinr_db={result['actual_sample_sinr_db']:.6f}")
    print(f"signal_length={len(mixture)}")
    print(f"prediction_length={len(separated)}")
    print(f"mse={metrics['mse']:.10g}")
    print(f"msedb={metrics['msedb']:.6f}")
    print(f"ber={metrics['ber']:.10g}")
    print(f"berdb={metrics['berdb']:.6f}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
