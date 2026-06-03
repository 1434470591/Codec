import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.models.cycle_switchcodec import CycleSwitchAutoencoder


def parse_csv_numbers(value, cast):
    return [cast(item) for item in value.split(",") if item]


def build_model(device):
    return CycleSwitchAutoencoder(
        patch_channels=8,
        channels=[128, 256, 256],
        resnet_count=3,
        signal_length=2560,
        num_experts=2,
        fsq_bits=6,
        residual_fsq_levels=[3, 3, 3],
        num_transformer_blocks=4,
        samples_per_symbol=16,
    ).to(device)


def print_cuda_context():
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.device_count =", torch.cuda.device_count())
    print("torch.cuda.current_device =", torch.cuda.current_device())
    print("torch.cuda.get_device_name(0) =", torch.cuda.get_device_name(0))
    print("torch.cuda.memory_allocated =", torch.cuda.memory_allocated())
    print("torch.cuda.max_memory_allocated =", torch.cuda.max_memory_allocated())


def enforce_gpu1():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "1":
        raise RuntimeError("This probe must be launched with CUDA_VISIBLE_DEVICES=1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")


def random_batch(batch_size, device):
    return torch.randn(batch_size, 5120, device=device)


def run_step(model, optimizer, batch_size, lr=None):
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x = random_batch(batch_size, next(model.parameters()).device)
    optimizer.zero_grad(set_to_none=True)
    out, aux_loss = model(x)
    loss = F.mse_loss(out, x) + aux_loss
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss.item()}")
    loss.backward()
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError("Non-finite gradient detected")
    optimizer.step()
    return loss.item()


def expert_counts(model):
    expert_ids = model.last_expert_ids
    if expert_ids is None:
        return []
    counts = torch.bincount(expert_ids.flatten().cpu(), minlength=model.num_experts)
    return counts.tolist()


def shape_test(device):
    model = build_model(device)
    x = random_batch(2, device)
    out, aux_loss = model(x)
    tokens = model.encode(x)
    decoded = model.decode(tokens)
    loss = F.mse_loss(out, x) + aux_loss
    loss.backward()

    print("shape.forward =", tuple(out.shape), "aux_finite =", bool(torch.isfinite(aux_loss)))
    print("shape.encode =", tuple(tokens.shape), "tokens_minmax =", int(tokens.min()), int(tokens.max()))
    print("shape.decode =", tuple(decoded.shape))
    print("shape.vocab_size =", model.vocab_size)
    print("shape.expert_counts =", expert_counts(model))


def oom_sweep(batches, device):
    max_safe = None
    for batch_size in batches:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = build_model(device)
        try:
            loss = run_step(model, optimizer=None, batch_size=batch_size, lr=5e-6)
            max_mem = torch.cuda.max_memory_allocated()
            print(f"oom.batch={batch_size} status=ok loss={loss:.6g} max_allocated={max_mem}")
            max_safe = batch_size
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print(f"oom.batch={batch_size} status=oom")
            del model
            torch.cuda.empty_cache()
            break
        del model
    if max_safe is None:
        raise RuntimeError("No safe batch size found")
    train_batch = max(1, math.floor(max_safe * 0.75))
    print("oom.max_safe_batch =", max_safe)
    print("oom.selected_train_batch =", train_batch)
    return train_batch


def lr_smoke(lrs, batch_size, steps, device):
    for lr in lrs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = build_model(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            losses.append(run_step(model, optimizer, batch_size=batch_size))
        counts = expert_counts(model)
        max_mem = torch.cuda.max_memory_allocated()
        print(
            f"lr.lr={lr:g} status=ok first_loss={losses[0]:.6g} "
            f"last_loss={losses[-1]:.6g} expert_counts={counts} max_allocated={max_mem}"
        )
        del model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["shape", "oom", "lr", "all"], default="all")
    parser.add_argument("--batches", default="16,32,64,96,128,192,256")
    parser.add_argument("--lrs", default="1e-5,5e-6,2e-6")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--train-batch", type=int, default=None)
    args = parser.parse_args()

    enforce_gpu1()
    device = torch.device("cuda:0")
    print_cuda_context()

    selected_batch = args.train_batch
    if args.mode in ("shape", "all"):
        shape_test(device)
    if args.mode in ("oom", "all"):
        selected_batch = oom_sweep(parse_csv_numbers(args.batches, int), device)
    if args.mode in ("lr", "all"):
        if selected_batch is None:
            selected_batch = 64
        lr_smoke(parse_csv_numbers(args.lrs, float), selected_batch, args.steps, device)

    print_cuda_context()


if __name__ == "__main__":
    main()
