#!/usr/bin/env python
"""Generate spectrum, Codec token-flow, and AR Transformer figures."""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal import datastore


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.models.cycle_switchcodec import CycleSwitchAutoencoder  # noqa: E402
from scripts.plot_single_sample_separation_spectrum import (  # noqa: E402
    CHINESE_FONT_NAME,
    DEFAULT_FREQUENCY_ZOOM_HALF_WIDTH,
    INTERFERENCES,
    MODULATIONS,
    generate_spectrum_plot,
)


AR_INTERFERENCES = ("cs2", "cs3", "cs5g1", "emi")
CODEC_SOURCES = ("selected-soi", "val-qpsk", "val-bpsk")
DEFAULT_CODEC_RUN = (
    REPO_ROOT / "runs" / "cycle_switchcodec_bpsk_qpsk_patent_bs256_cosine_lr1e-4_to1e-6"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate patent result visualizations.")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--spectrum-interference", choices=INTERFERENCES, default="cs5g1")
    parser.add_argument("--spectrum-modulation", choices=MODULATIONS, default="qpsk")
    parser.add_argument("--sinr-db", type=float, default=0.0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--codec-source", choices=CODEC_SOURCES, default="selected-soi")
    parser.add_argument("--ar-interference", choices=AR_INTERFERENCES, default="cs5g1")
    parser.add_argument(
        "--include-codec-loss",
        action="store_true",
        help="Also regenerate the Codec validation-MSE loss figure.",
    )
    parser.add_argument("--codec-run-dir", default=str(DEFAULT_CODEC_RUN))
    parser.add_argument("--codec-checkpoint-name", default="best_val.ckpt")
    parser.add_argument("--ar-wandb-file", default=None)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--nfft", type=int, default=None)
    parser.add_argument(
        "--frequency-zoom-half-width",
        type=float,
        default=DEFAULT_FREQUENCY_ZOOM_HALF_WIDTH,
    )
    parser.add_argument("--time-samples", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "patent" / "output" / "04_result_plots"),
    )
    return parser.parse_args()


def prompt_choice(label, choices, default):
    choices_text = "/".join(choices)
    while True:
        value = input(f"{label} [{choices_text}] (default: {default}): ").strip() or default
        if value in choices:
            return value
        print(f"Invalid choice: {value}")


def prompt_number(label, default, cast):
    while True:
        value = input(f"{label} (default: {default}): ").strip()
        if not value:
            return default
        try:
            return cast(value)
        except ValueError:
            print(f"Invalid value: {value}")


def apply_interactive_choices(args):
    print("Select the scene for the four-spectrum figure.")
    args.spectrum_interference = prompt_choice(
        "CS interference", INTERFERENCES, args.spectrum_interference
    )
    args.spectrum_modulation = prompt_choice(
        "Modulation", MODULATIONS, args.spectrum_modulation
    )
    args.sinr_db = prompt_number("SINR (dB)", args.sinr_db, float)
    args.sample_index = prompt_number("Sample index", args.sample_index, int)

    print("\nSelect the scene for the Codec reconstruction figure.")
    args.codec_source = prompt_choice("Codec input source", CODEC_SOURCES, args.codec_source)

    print("\nSelect the scene for the AR Transformer validation-loss figure.")
    args.ar_interference = prompt_choice(
        "AR interference", AR_INTERFERENCES, args.ar_interference
    )
    return args


def sinr_label(sinr_db):
    if sinr_db < 0:
        return f"minus{abs(int(sinr_db))}"
    return f"plus{int(sinr_db)}"


def output_paths(output_dir, args):
    stem = (
        f"{args.spectrum_interference}_{args.spectrum_modulation}_"
        f"sinr_{sinr_label(args.sinr_db)}_sample{args.sample_index:06d}"
    )
    return {
        "spectrum": output_dir / f"{stem}_four_spectra.pdf",
        "codec_loss": output_dir / "cycle_switchcodec_validation_mse_loss.pdf",
        "codec_reconstruction": output_dir / (
            f"cycle_switchcodec_soi_token_reconstruction_{stem}.pdf"
        ),
        "ar_loss": output_dir / (
            f"{args.ar_interference}_ar_transformer_validation_cross_entropy_loss.pdf"
        ),
    }


def load_tensorboard_scalar(event_file, tag):
    accumulator = EventAccumulator(str(event_file))
    accumulator.Reload()
    available = accumulator.Tags().get("scalars", [])
    if tag not in available:
        raise KeyError(f"Missing TensorBoard scalar {tag!r}; available={available}")
    events = accumulator.Scalars(tag)
    steps = np.asarray([event.step for event in events], dtype=np.int64)
    values = np.asarray([event.value for event in events], dtype=np.float64)
    finite = np.isfinite(values)
    return steps[finite], values[finite]


def find_single_file(root, pattern):
    files = sorted(root.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {pattern!r} under {root}, found {len(files)}")
    return files[0]


def plot_validation_loss(steps, values, title, ylabel, output, decimal_log_ticks=None):
    if output.suffix.lower() != ".pdf":
        raise ValueError(f"Loss-curve output must be a PDF path: {output}")

    if len(values) == 0 or np.any(values <= 0):
        raise ValueError(f"{title} requires finite positive validation losses")
    best_index = int(np.argmin(values))
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(steps, values, color="#1976D2", linewidth=1.3, label="验证损失")
    axis.scatter(
        [steps[best_index]],
        [values[best_index]],
        color="#C62828",
        s=35,
        zorder=3,
        label=f"最优值：{values[best_index]:.6g}",
    )
    axis.set_yscale("log")
    if decimal_log_ticks is not None:
        axis.yaxis.set_major_locator(FixedLocator(decimal_log_ticks))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    if title:
        axis.set_title(title)
    axis.set_xlabel("训练轮次" if np.array_equal(steps, np.arange(len(steps))) else "训练步数")
    axis.set_ylabel(ylabel)
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return {"count": len(values), "best_step": int(steps[best_index]), "best_loss": values[best_index]}


def load_codec_model(run_dir, checkpoint_name, device):
    with (run_dir / "config").open() as f:
        config = yaml.safe_load(f)
    model_config = dict(config["model"])
    model_config.pop("_target_", None)
    if model_config.get("signal_length") == "${dataset.signal_length}":
        model_config["signal_length"] = int(config["dataset"]["signal_length"])
    model = CycleSwitchAutoencoder(**model_config).to(device)
    checkpoint = run_dir / checkpoint_name
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing Codec checkpoint: {checkpoint}")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model, config, checkpoint


def load_codec_signal(source, selected_soi, signal_length):
    if source == "selected-soi":
        return selected_soi, "所选监督目标信号（SOI）"
    modulation = source.split("-", maxsplit=1)[1]
    path = (
        REPO_ROOT
        / "datasets"
        / "patent"
        / "bpsk_qpsk_50_50"
        / "val"
        / f"{modulation}_sig_000000.npy"
    )
    signal = np.asarray(np.load(path))
    if len(signal) < signal_length:
        raise ValueError(f"Codec source is shorter than {signal_length}: {path}")
    return signal[:signal_length].astype(np.complex64), f"验证集 {modulation.upper()} 样本 000000"


def decompose_codec_tokens(model, tokens):
    base_vocab_size = model.quantizer.base_vocab_size
    residual_vocab_size = model.quantizer.residual_vocab_size
    base_idx = tokens % base_vocab_size
    tmp = torch.div(tokens, base_vocab_size, rounding_mode="floor")
    residual_idx = tmp % residual_vocab_size
    expert_id = torch.div(tmp, residual_vocab_size, rounding_mode="floor")
    repacked = (
        (expert_id * residual_vocab_size + residual_idx) * base_vocab_size + base_idx
    )
    if not torch.equal(repacked, tokens):
        raise RuntimeError("Parsed Codec token indices do not reconstruct the original tokens")
    token_arrays = {
        "composite": tokens.detach().cpu().numpy()[0],
        "expert": expert_id.detach().cpu().numpy()[0],
        "residual": residual_idx.detach().cpu().numpy()[0],
        "base": base_idx.detach().cpu().numpy()[0],
        "base_vocab_size": base_vocab_size,
        "residual_vocab_size": residual_vocab_size,
        "num_experts": model.quantizer.num_experts,
        "repack_verified": True,
    }
    for key in ("composite", "expert", "residual", "base"):
        values, counts = np.unique(token_arrays[key], return_counts=True)
        token_arrays[f"{key}_unique_values"] = values
        token_arrays[f"{key}_unique_counts"] = counts
    return token_arrays


def codec_reconstruct(model, signal, device):
    tensor = (
        torch.view_as_real(torch.from_numpy(signal.astype(np.complex64)))
        .to(torch.float32)
        .reshape(1, -1)
        .to(device)
    )
    with torch.inference_mode():
        features = model._extract_features(tensor)
        encoded_channels_first = model.down_sampler(tensor)
        encoded_latent = encoded_channels_first.permute(0, 2, 1)
        tokens = model.quantizer.encode(encoded_latent, features)
        quantized_latent = model.quantizer.decode(tokens)
        reconstruction = model.up_sampler(quantized_latent.permute(0, 2, 1))
        router_probs = model.quantizer.router(encoded_latent, features)

        public_tokens = model.encode(tensor)
        public_reconstruction = model.decode(tokens)
        token_data = decompose_codec_tokens(model, tokens)

    expected_input_shape = (1, model.get_input_length())
    expected_token_shape = (1, model.get_token_count())
    expected_latent_shape = (
        1,
        model.get_token_count(),
        model.down_sampler.final_conv.out_channels,
    )
    actual_shapes = {
        "input_iq": tuple(tensor.shape),
        "encoded_latent": tuple(encoded_latent.shape),
        "tokens": tuple(tokens.shape),
        "quantized_latent": tuple(quantized_latent.shape),
        "reconstruction_iq": tuple(reconstruction.shape),
    }
    expected_shapes = {
        "input_iq": expected_input_shape,
        "encoded_latent": expected_latent_shape,
        "tokens": expected_token_shape,
        "quantized_latent": expected_latent_shape,
        "reconstruction_iq": expected_input_shape,
    }
    if actual_shapes != expected_shapes:
        raise RuntimeError(
            f"Unexpected Codec data-flow shapes: actual={actual_shapes}, expected={expected_shapes}"
        )
    if not torch.equal(tokens, public_tokens):
        raise RuntimeError("Explicit Codec token path differs from model.encode()")
    if not torch.allclose(reconstruction, public_reconstruction, rtol=0.0, atol=1e-7):
        raise RuntimeError("Explicit Codec reconstruction path differs from model.decode()")

    mse = torch.mean((reconstruction - tensor) ** 2).item()
    reconstruction_complex = (
        torch.view_as_complex(reconstruction.reshape(1, -1, 2).contiguous())
        .detach()
        .cpu()
        .numpy()[0]
    )
    shape_data = {
        **actual_shapes,
        "input_complex_samples": len(signal),
        "reconstruction_complex_samples": len(reconstruction_complex),
        "public_path_verified": True,
    }
    latent_data = {
        "encoded": encoded_latent.detach().cpu().numpy()[0],
        "quantized": quantized_latent.detach().cpu().numpy()[0],
        "features": features.detach().cpu().numpy()[0],
        "router_probs": router_probs.detach().cpu().numpy()[0],
        "per_token_quantization_error": torch.mean(
            (encoded_latent - quantized_latent) ** 2,
            dim=-1,
        ).detach().cpu().numpy()[0],
        "quantization_mse": torch.mean((encoded_latent - quantized_latent) ** 2).item(),
    }
    return reconstruction_complex, mse, tuple(tokens.shape), token_data, latent_data, shape_data


def format_shape(shape):
    return " x ".join(str(dimension) for dimension in shape)


def map_categories(values):
    unique = np.unique(values)
    lookup = {value: idx for idx, value in enumerate(unique.tolist())}
    mapped = np.asarray([lookup[value] for value in values], dtype=np.int64)
    return mapped, unique


def sample_token_frequency_text(token_data):
    pairs = sorted(
        zip(
            token_data["composite_unique_values"].tolist(),
            token_data["composite_unique_counts"].tolist(),
        ),
        key=lambda item: (-item[1], item[0]),
    )
    top_pairs = pairs[:8]
    entries = "，".join(f"{value}:{count}" for value, count in top_pairs)
    if len(pairs) > len(top_pairs):
        entries += "，..."
    return entries


def select_iq_active_window(signal, window_length, step=16):
    if window_length <= 0:
        raise ValueError("window_length must be positive")
    if len(signal) < window_length:
        raise ValueError(
            f"Signal length {len(signal)} is shorter than requested window {window_length}"
        )

    best = None
    for start in range(0, len(signal) - window_length + 1, step):
        segment = signal[start : start + window_length]
        real_std = float(np.std(segment.real))
        imag_std = float(np.std(segment.imag))
        score = min(real_std, imag_std)
        if best is None or score > best["score"]:
            best = {
                "start": start,
                "end": start + window_length,
                "score": score,
                "real_std": real_std,
                "imag_std": imag_std,
            }
    if best is None:
        raise RuntimeError("Unable to select an I/Q active signal window")
    return best


class FigureArrow(FancyArrowPatch):
    """A figure-coordinate arrow that does not belong to any subplot."""

    def __init__(self, start, end, **kwargs):
        super().__init__(
            start,
            end,
            arrowstyle=kwargs.pop("arrowstyle", "->"),
            mutation_scale=kwargs.pop("mutation_scale", 12),
            linewidth=kwargs.pop("linewidth", 1.2),
            color=kwargs.pop("color", "#455A64"),
            transform=kwargs.pop("transform"),
            **kwargs,
        )


def plot_codec_token_flow(
    signal,
    reconstruction,
    token_data,
    latent_data,
    shape_data,
    title,
    mse,
    output,
    time_samples,
    window_reference_signal=None,
    window_reference_label="监督目标信号",
):
    if output.suffix.lower() != ".pdf":
        raise ValueError(f"Codec data-flow output must be a PDF path: {output}")

    sample_count = min(time_samples, len(signal))
    reference_signal = signal if window_reference_signal is None else window_reference_signal
    if len(reference_signal) != len(signal):
        raise ValueError(
            "Window reference signal length must match the Codec signal length: "
            f"reference={len(reference_signal)}, signal={len(signal)}"
        )
    window = select_iq_active_window(reference_signal, sample_count)
    window_slice = slice(window["start"], window["end"])
    x = np.arange(window["start"], window["end"])
    signal_limit = 1.05 * max(
        float(np.max(np.abs(signal[window_slice]))),
        float(np.max(np.abs(reconstruction[window_slice]))),
    )

    fig = plt.figure(figsize=(18, 7.2))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=(1.05, 1.45, 1.05),
        wspace=0.3,
    )
    soi_axis = fig.add_subplot(grid[0, 0])
    latent_axis = fig.add_subplot(grid[0, 1], projection="3d")
    recon_axis = fig.add_subplot(grid[0, 2], sharex=soi_axis, sharey=soi_axis)

    soi_axis.plot(x, signal.real[window_slice], color="#C62828", linewidth=1.0, label="I")
    soi_axis.plot(x, signal.imag[window_slice], color="#EF6C00", linewidth=1.0, label="Q")
    soi_axis.set_title("(a) 监督目标信号（SOI）输入")

    encoded = latent_data["encoded"]
    quantized = latent_data["quantized"]
    for z_point, zq_point in zip(encoded, quantized):
        latent_axis.plot(
            [z_point[0], zq_point[0]],
            [z_point[1], zq_point[1]],
            [z_point[2], zq_point[2]],
            color="#78909C",
            alpha=0.22,
            linewidth=0.45,
        )
    latent_axis.scatter(
        encoded[:, 0],
        encoded[:, 1],
        encoded[:, 2],
        s=14,
        facecolors="none",
        edgecolors="#9E9E9E",
        linewidths=0.7,
        alpha=0.75,
        label="连续潜变量 z",
    )
    latent_axis.scatter(
        quantized[:, 0],
        quantized[:, 1],
        quantized[:, 2],
        s=28,
        marker="s",
        color="#1976D2",
        edgecolors="#263238",
        linewidths=0.25,
        alpha=0.92,
        label="量化潜变量 zq",
    )
    latent_axis.set_title("(b) 离散量化空间：z → token → zq")
    latent_axis.set_xlabel("潜变量第1维")
    latent_axis.set_ylabel("潜变量第2维")
    latent_axis.set_zlabel("潜变量第3维")
    latent_axis.view_init(elev=23, azim=-48)
    latent_axis.grid(True, alpha=0.25)
    legend_items = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor="#9E9E9E", markerfacecolor="none", label="连续潜变量 z"),
        Line2D([0], [0], marker="s", color="none", markeredgecolor="#263238", markerfacecolor="#1976D2", label="量化潜变量 zq"),
        Line2D([0], [0], color="#78909C", linewidth=0.8, label="量化位移"),
    ]
    latent_axis.legend(handles=legend_items, loc="upper left", fontsize=8)

    recon_axis.plot(
        x,
        reconstruction.real[window_slice],
        color="#1565C0",
        linewidth=1.0,
        label="I",
    )
    recon_axis.plot(
        x,
        reconstruction.imag[window_slice],
        color="#00838F",
        linewidth=1.0,
        label="Q",
    )
    recon_axis.set_title("(c) 重建目标信号（SOI）输出")

    for axis in (soi_axis, recon_axis):
        axis.set_xlabel("复采样点索引")
        axis.set_ylim(-signal_limit, signal_limit)
        axis.grid(True, alpha=0.25)
    soi_axis.legend(loc="upper right")
    soi_axis.set_ylabel("幅度")
    recon_axis.text(
        0.03,
        0.95,
        f"显示片段：{window['start']}–{window['end'] - 1}\n"
        f"由{window_reference_label}变化选择\n"
        f"参考 std(I)={window['real_std']:.3f}, std(Q)={window['imag_std']:.3f}\n"
        f"重建 MSE={mse:.8g}",
        transform=recon_axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFFFF", "edgecolor": "#B0BEC5", "alpha": 0.85},
    )

    flow_labels = (
        (
            f"{shape_data['input_complex_samples']} 个复采样点\n"
            f"I/Q 输入：{format_shape(shape_data['input_iq'])}"
        ),
        f"编码潜变量\n{format_shape(shape_data['encoded_latent'])}",
        f"离散复合 token\n{format_shape(shape_data['tokens'])}",
        f"量化潜变量\n{format_shape(shape_data['quantized_latent'])}",
        (
            f"I/Q 输出：{format_shape(shape_data['reconstruction_iq'])}\n"
            f"{shape_data['reconstruction_complex_samples']} 个复采样点"
        ),
    )
    flow_positions = (0.075, 0.285, 0.5, 0.715, 0.925)
    for position, label in zip(flow_positions, flow_labels):
        fig.text(
            position,
            0.88,
            label,
            ha="center",
            va="center",
            fontsize=17,
            bbox={"boxstyle": "round,pad=0.62", "facecolor": "#F5F7FA", "edgecolor": "#78909C"},
        )
    for position in (0.1825, 0.3925, 0.6075, 0.8225):
        fig.text(position, 0.88, "→", ha="center", va="center", fontsize=20)

    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.12, top=0.76, wspace=0.22)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return window


def default_ar_wandb_file(interference):
    root = (
        REPO_ROOT
        / "ckpts"
        / f"patent_{interference}_qllm_2560_cycle_switchcodec_bs128_2gpu_fp16"
        / "wandb"
    )
    return find_single_file(root, "offline-run-*/run-*.wandb")


def load_wandb_history_scalar(wandb_file, tag):
    store = datastore.DataStore()
    store.open_for_scan(str(wandb_file))
    points = []
    while True:
        data = store.scan_data()
        if data is None:
            break
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") != "history":
            continue
        row = {
            "/".join(item.nested_key) if item.nested_key else item.key: json.loads(item.value_json)
            for item in record.history.item
        }
        if tag in row and "_step" in row and math.isfinite(float(row[tag])):
            points.append((int(row["_step"]), float(row[tag])))
    if not points:
        raise KeyError(f"No finite {tag!r} values found in {wandb_file}")
    return np.asarray([x[0] for x in points]), np.asarray([x[1] for x in points])


def main():
    args = parse_args()
    if not args.non_interactive:
        args = apply_interactive_choices(args)
    if args.sample_index < 0 or args.time_samples <= 0:
        raise ValueError("sample-index must be non-negative and time-samples must be positive")

    output_dir = Path(args.output_dir)
    outputs = output_paths(output_dir, args)
    output_dir.mkdir(parents=True, exist_ok=True)

    spectrum_result = generate_spectrum_plot(
        interference=args.spectrum_interference,
        modulation=args.spectrum_modulation,
        sinr_db=args.sinr_db,
        sample_index=args.sample_index,
        device=args.device,
        output=outputs["spectrum"],
        nfft=args.nfft,
        frequency_zoom_half_width=args.frequency_zoom_half_width,
    )

    codec_run_dir = Path(args.codec_run_dir)
    codec_loss_result = None
    if args.include_codec_loss:
        codec_event = find_single_file(codec_run_dir, "events.out.tfevents.*")
        codec_steps, codec_losses = load_tensorboard_scalar(codec_event, "val/loss")
        codec_loss_result = plot_validation_loss(
            codec_steps,
            codec_losses,
            "CycleSwitch Codec 验证集重建损失",
            "验证集 MSE 损失",
            outputs["codec_loss"],
        )

    codec_model, codec_config, codec_checkpoint = load_codec_model(
        codec_run_dir, args.codec_checkpoint_name, args.device
    )
    codec_signal, codec_signal_label = load_codec_signal(
        args.codec_source,
        spectrum_result["target"],
        int(codec_config["dataset"]["signal_length"]),
    )
    (
        codec_reconstruction,
        codec_mse,
        token_shape,
        token_data,
        codec_latent_data,
        codec_shape_data,
    ) = codec_reconstruct(
        codec_model, codec_signal, args.device
    )
    codec_window = plot_codec_token_flow(
        codec_signal,
        codec_reconstruction,
        token_data,
        codec_latent_data,
        codec_shape_data,
        codec_signal_label,
        codec_mse,
        outputs["codec_reconstruction"],
        args.time_samples,
        window_reference_signal=spectrum_result["interference_signal"],
        window_reference_label="干扰信号",
    )

    ar_wandb_file = Path(args.ar_wandb_file) if args.ar_wandb_file else default_ar_wandb_file(args.ar_interference)
    ar_steps, ar_losses = load_wandb_history_scalar(ar_wandb_file, "val/loss")
    ar_loss_result = plot_validation_loss(
        ar_steps,
        ar_losses,
        "",
        "验证集交叉熵损失",
        outputs["ar_loss"],
        decimal_log_ticks=(0.5, 0.6, 0.8, 1.0, 1.2),
    )

    print(f"spectrum_output={outputs['spectrum']}")
    print(f"chinese_font={CHINESE_FONT_NAME}")
    print(f"spectrum_sample={spectrum_result['sample_path']}")
    print(f"spectrum_actual_sinr_db={spectrum_result['actual_sample_sinr_db']:.6f}")
    print(f"spectrum_msedb={spectrum_result['metrics']['msedb']:.6f}")
    print(f"spectrum_berdb={spectrum_result['metrics']['berdb']:.6f}")
    print(f"spectrum_signal_length={len(spectrum_result['mixture'])}")
    print(f"spectrum_prediction_length={len(spectrum_result['separated'])}")
    print(
        "mixture_identity_max_abs_error="
        f"{np.max(np.abs(spectrum_result['target'] + spectrum_result['interference_signal'] - spectrum_result['mixture'])):.10g}"
    )
    if codec_loss_result is not None:
        print(f"codec_loss_output={outputs['codec_loss']}")
        print(f"codec_loss_count={codec_loss_result['count']}")
        print(f"codec_best_epoch={codec_loss_result['best_step']}")
        print(f"codec_best_val_mse={codec_loss_result['best_loss']:.10g}")
    print(f"codec_checkpoint={codec_checkpoint}")
    print(f"codec_reconstruction_output={outputs['codec_reconstruction']}")
    print(f"codec_reconstruction_mse={codec_mse:.10g}")
    print(f"codec_reconstruction_length={len(codec_reconstruction)}")
    print(f"codec_token_shape={token_shape}")
    print(f"codec_encoded_latent_shape={codec_latent_data['encoded'].shape}")
    print(f"codec_quantized_latent_shape={codec_latent_data['quantized'].shape}")
    print(f"codec_quantization_mse={codec_latent_data['quantization_mse']:.10g}")
    print(
        "codec_display_window="
        f"{codec_window['start']}:{codec_window['end']},"
        f"std_i={codec_window['real_std']:.10g},"
        f"std_q={codec_window['imag_std']:.10g}"
    )
    print("codec_display_window_reference=interference_signal")
    print(f"codec_token_repack_verified={token_data['repack_verified']}")
    print(f"codec_public_path_verified={codec_shape_data['public_path_verified']}")
    print(
        "codec_data_flow_shapes="
        + ",".join(
            f"{name}={shape}"
            for name, shape in codec_shape_data.items()
            if name not in {"input_complex_samples", "reconstruction_complex_samples", "public_path_verified"}
        )
    )
    print(
        "codec_token_ranges="
        f"composite[{token_data['composite'].min()},{token_data['composite'].max()}],"
        f"expert[{token_data['expert'].min()},{token_data['expert'].max()}],"
        f"residual[{token_data['residual'].min()},{token_data['residual'].max()}],"
        f"base[{token_data['base'].min()},{token_data['base'].max()}]"
    )
    print(f"codec_sample_composite_token_frequency={sample_token_frequency_text(token_data)}")
    print(f"ar_wandb_file={ar_wandb_file}")
    print(f"ar_loss_output={outputs['ar_loss']}")
    print(f"ar_loss_count={ar_loss_result['count']}")
    print(f"ar_best_step={ar_loss_result['best_step']}")
    print(f"ar_best_val_cross_entropy={ar_loss_result['best_loss']:.10g}")


if __name__ == "__main__":
    main()
