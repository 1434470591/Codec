import argparse
import json
import random
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.datasets import SequenceDataset
from quant.models.cnn import Autoencoder
from quant.utils import RelativeMSELoss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a codec checkpoint on a standalone SequenceDataset root."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing config and checkpoints.")
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Directory containing .npy files for strict external evaluation.",
    )
    parser.add_argument(
        "--checkpoint-name",
        default="model_best.ckpt",
        help="Checkpoint filename inside run-dir.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", default=None, help="Torch device, defaults to cuda if available.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic crops.")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap for quick benchmarking or debugging.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory for saving evaluation summaries.",
    )
    parser.add_argument(
        "--results-name",
        default=None,
        help="Optional output filename. Defaults to an auto-generated JSON name.",
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def build_result_path(results_dir: Path, args, run_dir: Path, dataset_root: Path):
    if args.results_name is not None:
        return results_dir / args.results_name

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dataset_name = dataset_root.name
    run_name = run_dir.name
    suffix = f"first{args.max_batches}" if args.max_batches is not None else "full"
    return results_dir / f"{run_name}_{dataset_name}_{args.device or 'auto'}_{suffix}_{timestamp}.json"


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    dataset_root = Path(args.dataset_root)
    config = load_run_config(run_dir)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size or config["training"]["batch_size"]
    checkpoint_path = run_dir / args.checkpoint_name

    set_seed(args.seed)

    dataset_cfg = dict(config["dataset"])
    dataset_cfg["root_dir"] = str(dataset_root)
    dataset_cfg.pop("_target_", None)
    dataset = SequenceDataset(**dataset_cfg)
    dataset.soi_files = sorted(dataset.soi_files)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )

    model, resolved_model_cfg = build_model(config["model"], config["dataset"], device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    mse_criterion = torch.nn.MSELoss()
    rel_mse_criterion = RelativeMSELoss()

    total_mse = 0.0
    total_rel_mse = 0.0
    total_items = 0
    total_batches = 0
    token_shape = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating codec"), start=1):
            batch = batch.to(device, non_blocking=True)
            if token_shape is None:
                token_shape = tuple(model.encode(batch[:1]).shape)
            recon = model(batch)
            cur_size = batch.shape[0]
            total_mse += mse_criterion(recon, batch).item() * cur_size
            total_rel_mse += rel_mse_criterion(recon, batch).item() * cur_size
            total_items += cur_size
            total_batches = batch_idx
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = build_result_path(results_dir, args, run_dir, dataset_root)
    result = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "dataset_root": str(dataset_root),
        "dataset_size": len(dataset),
        "evaluated_batches": total_batches,
        "evaluated_items": total_items,
        "signal_length": dataset_cfg["signal_length"],
        "device": device,
        "batch_size": batch_size,
        "seed": args.seed,
        "token_shape": list(token_shape) if token_shape is not None else None,
        "resolved_model_config": resolved_model_cfg,
        "mean_mse": total_mse / total_items,
        "mean_relative_mse": total_rel_mse / total_items,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    print(f"run_dir={run_dir}")
    print(f"checkpoint={checkpoint_path}")
    print(f"dataset_root={dataset_root}")
    print(f"dataset_size={len(dataset)}")
    print(f"evaluated_batches={total_batches}")
    print(f"evaluated_items={total_items}")
    print(f"signal_length={dataset_cfg['signal_length']}")
    print(f"device={device}")
    print(f"batch_size={batch_size}")
    print(f"seed={args.seed}")
    print(f"token_shape={token_shape}")
    print(f"resolved_model_config={resolved_model_cfg}")
    print(f"mean_mse={total_mse / total_items:.10f}")
    print(f"mean_relative_mse={total_rel_mse / total_items:.10f}")
    print(f"results_file={result_path}")


if __name__ == "__main__":
    main()
