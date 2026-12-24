"""Evaluation on the held-out LiTS CT test split (atlas_lits protocol).

Reports per-class Dice / IoU / Precision / Recall over whole volumes and, for
the tumour class, a valid-only mean that excludes tumour-negative cases.
"""

import os
import json
import argparse
import logging

import torch
from torch.utils.data import DataLoader

from config import Config
from datasets import build_splits
from models import DSFCMGN
from train import _json_safe, evaluate_dataset, inspect_startup_batches


def get_test_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("dsf_cmgn_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(log_dir, "test.log"))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def build_model(cfg: Config, device: torch.device) -> DSFCMGN:
    model = DSFCMGN(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        num_levels=cfg.num_levels,
        f_th=cfg.f_th,
        density_ratio=cfg.density_ratio,
        freq_embed_channels=cfg.freq_embed_channels,
        proj_ratio=cfg.proj_ratio,
        with_discriminator=True,
    ).to(device)
    return model


def main(args):
    cfg = Config()
    if args.protocol:
        cfg.protocol = args.protocol
    if args.patch_size:
        cfg.patch_size = tuple(int(p) for p in args.patch_size)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    if args.eval_mode is None:
        args.eval_mode = "patch" if args.smoke else "full"

    run_name = f"{cfg.protocol}_seed{cfg.seed}"
    cfg.log_dir = args.log_dir if args.log_dir else os.path.join("logs", run_name)
    os.makedirs(cfg.log_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    logger = get_test_logger(cfg.log_dir)
    logger.info(f"Using device: {device}")

    splits = build_splits(cfg, smoke=args.smoke, logger=logger)
    src_train = splits["source_train"]
    src_val = splits["source_val"]
    tgt_train = splits["target_train"]
    tgt_test = splits["target_test"]
    logger.info(
        f"Loaded datasets | source train={len(src_train)}  source val={len(src_val)}  "
        f"target adapt={len(tgt_train)}  target test={len(tgt_test)}"
    )

    source_loader = DataLoader(src_train, batch_size=1, shuffle=False,
                               num_workers=cfg.num_workers, drop_last=False)
    target_loader = DataLoader(tgt_train, batch_size=1, shuffle=False,
                               num_workers=cfg.num_workers, drop_last=False)
    test_loader = DataLoader(tgt_test, batch_size=1, shuffle=False,
                             num_workers=cfg.num_workers, drop_last=False)
    inspect_startup_batches(source_loader, target_loader, test_loader, logger, cfg,
                            eval_name="LiTS test")

    model = build_model(cfg, device)
    ckpt_path = args.ckpt if args.ckpt else os.path.join("checkpoints", run_name, "best_model.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_key = "ema_model" if args.use_ema and "ema_model" in checkpoint else "model"
    model.load_state_dict(checkpoint[state_key], strict=True)
    logger.info(f"Loaded checkpoint: {ckpt_path} ({state_key})")

    metrics = evaluate_dataset(
        model, tgt_test, device, cfg.num_classes,
        stride=args.eval_stride,
        mode=args.eval_mode,
        amp_enabled=bool(cfg.use_amp and device.type == "cuda"),
        infer_batch=args.infer_batch,
        max_cases=args.eval_limit,
        logger=logger,
    )

    logger.info(
        f"[Test] n_total={metrics['n_test_total']}  "
        f"n_tumor_positive={metrics['n_tumor_positive']}  "
        f"n_tumor_negative={metrics['n_tumor_negative']}"
    )
    for name in ("dice_per_class", "iou_per_class", "precision_per_class", "recall_per_class"):
        logger.info(f"[Test] {name}={[f'{v:.4f}' for v in metrics[name]]}")
    logger.info(
        f"[Test] tumor_dice_valid_only={metrics['tumor_dice_valid_only']:.4f}  "
        f"liver_dice={metrics['dice_per_class'][1]:.4f}  "
        f"mean_dice_valid={metrics['mean_dice_valid']:.4f}"
    )

    report = {
        "checkpoint": ckpt_path,
        "state_key": state_key,
        "protocol": cfg.protocol,
        "seed": cfg.seed,
        "epoch": checkpoint.get("epoch"),
        **metrics,
    }
    report_path = os.path.join(cfg.log_dir, "test_metrics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2)
    logger.info(f"Test metrics saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DSF-CMGN on the LiTS CT test split")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--protocol", type=str, default=None,
                        choices=["atlas_lits", "crc_lits"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-dir", type=str, default="")
    parser.add_argument("--patch-size", type=int, nargs=3, default=None)
    parser.add_argument("--eval-mode", type=str, default=None, choices=["full", "organ", "patch"],
                        help="'full' = sliding window over whole volume, 'organ' = liver-centred "
                             "crop, 'patch' = body-centred crop")
    parser.add_argument("--eval-stride", type=int, nargs=3, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--infer-batch", type=int, default=1)
    args = parser.parse_args()
    main(args)
