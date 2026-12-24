import argparse
import traceback

import torch
from torch.utils.data import DataLoader

from config import Config
from datasets import build_datasets


def label_histogram(y: torch.Tensor, num_classes: int) -> dict:
    values, counts = torch.unique(y.detach().cpu(), return_counts=True)
    hist = {int(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}
    invalid = [v for v in hist if v < 0 or v >= num_classes]
    if invalid:
        raise ValueError(f"Label values out of range [0, {num_classes - 1}]: {invalid}")
    return hist


def tensor_stats(x: torch.Tensor) -> dict:
    x_cpu = x.detach().cpu().float()
    return {
        "shape": tuple(x.shape),
        "dtype": str(x.dtype),
        "min": float(x_cpu.min().item()),
        "max": float(x_cpu.max().item()),
        "mean": float(x_cpu.mean().item()),
        "std": float(x_cpu.std().item()),
    }


def format_stats(name: str, x: torch.Tensor) -> str:
    stats = tensor_stats(x)
    return (
        f"{name}: shape={stats['shape']} dtype={stats['dtype']} "
        f"min={stats['min']:.4f} max={stats['max']:.4f} "
        f"mean={stats['mean']:.4f} std={stats['std']:.4f}"
    )


def inspect_sample(name: str, sample, num_classes: int):
    print(f"\n[{name}]")
    if isinstance(sample, (list, tuple)):
        if len(sample) != 2:
            raise ValueError(f"Unexpected sample format for {name}: {type(sample)}")
        x, y = sample
        if x.dim() != 4 or y.dim() != 3:
            raise ValueError(f"Unexpected sample shapes for {name}: x={tuple(x.shape)}, y={tuple(y.shape)}")
        print(format_stats("image", x))
        print(f"label: shape={tuple(y.shape)} dtype={y.dtype} hist={label_histogram(y, num_classes)}")
    else:
        x = sample
        if x.dim() != 4:
            raise ValueError(f"Unexpected sample shape for {name}: x={tuple(x.shape)}")
        print(format_stats("image", x))


def inspect_batch(name: str, batch, num_classes: int):
    print(f"\n[{name}]")
    if isinstance(batch, (list, tuple)):
        if len(batch) != 2:
            raise ValueError(f"Unexpected batch format for {name}: {type(batch)}")
        x, y = batch
        if x.dim() != 5 or y.dim() != 4:
            raise ValueError(f"Unexpected batch shapes for {name}: x={tuple(x.shape)}, y={tuple(y.shape)}")
        print(format_stats("image", x))
        print(f"label: shape={tuple(y.shape)} dtype={y.dtype} hist={label_histogram(y, num_classes)}")
    else:
        x = batch
        if x.dim() != 5:
            raise ValueError(f"Unexpected batch shape for {name}: x={tuple(x.shape)}")
        print(format_stats("image", x))


def main(args):
    cfg = Config()
    source_train, target_train, source_val = build_datasets(cfg, smoke=args.smoke)

    print(
        f"Datasets | MRI source train={len(source_train)} "
        f"CT target train={len(target_train)} MRI val={len(source_val)}"
    )

    inspect_sample("MRI source sample", source_train[0], cfg.num_classes)
    inspect_sample("CT target sample", target_train[0], cfg.num_classes)
    inspect_sample("MRI val sample", source_val[0], cfg.num_classes)

    batch_size = args.batch_size if args.batch_size is not None else cfg.batch_size
    source_loader = DataLoader(
        source_train,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    target_loader = DataLoader(
        target_train,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        source_val,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    inspect_batch("MRI source batch", next(iter(source_loader)), cfg.num_classes)
    inspect_batch("CT target batch", next(iter(target_loader)), cfg.num_classes)
    inspect_batch("MRI val batch", next(iter(val_loader)), cfg.num_classes)

    print("\nDataset debug completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug MRI-source / CT-target datasets")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    try:
        main(args)
    except Exception:
        traceback.print_exc()
        raise
