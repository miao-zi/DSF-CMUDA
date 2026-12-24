"""
Training script for DSF-CMGN
==============================
Implements the multi-task end-to-end training loop:

  Per iteration:
    1. [Optional] Apply Med-CFMix to augment source MRI batch with mixed samples
    2. Encoder forward pass on source (ATLAS MRI) and target (LiTS CT) batches
    3. Segmentation loss L_seg on source predictions
    4. Anatomical consistency loss L_consist on fused features vs. input
    5. Adversarial training:
         a. Discriminator step (maximise log D(z_s) + log(1-D(z_t)))
         b. Generator step     (minimise via GRL — encoder learns invariant features)
    6. Total encoder loss: L_total = L_seg + λ1·L_adv_G + λ2·L_consist
    7. EMA update for pseudo-label generation

Dataset note:
  The script expects two DataLoader objects:
    · source_loader : paired (image, label) — ATLAS MRI domain
    · target_loader : unpaired images only  — LiTS CT domain  (no labels needed)
  These will be wired up once the dataset module is provided separately.
  A placeholder dataset class `DummyDataset` is included for quick smoke-testing.
"""

from __future__ import annotations

import os
import csv
import json
import math
import time
import random
import logging
import argparse
from itertools import cycle

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from config               import Config
from datasets            import build_splits
from models               import DSFCMGN
from losses               import TotalLoss
from augmentation         import MedCFMix


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─── Logging ──────────────────────────────────────────────────────────────────

def get_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("dsf_cmgn")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def _label_histogram(y: torch.Tensor, num_classes: int) -> dict:
    values, counts = torch.unique(y.detach().cpu(), return_counts=True)
    hist = {int(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}
    invalid = [v for v in hist if v < 0 or v >= num_classes]
    if invalid:
        raise ValueError(f"Label values out of range [0, {num_classes - 1}]: {invalid}")
    return hist


def _tensor_range(x: torch.Tensor) -> tuple[float, float]:
    x_cpu = x.detach().cpu()
    return float(x_cpu.min().item()), float(x_cpu.max().item())


def _tensor_debug_summary(name: str, x: torch.Tensor) -> str:
    """Shape/dtype/finiteness/min-max summary without materialising a copy.

    Indexing a boolean mask on a 128x128x64 feature map allocates hundreds of
    megabytes, so statistics are computed on a strided sub-sample instead.
    """
    x_detached = x.detach()
    finite_mask = torch.isfinite(x_detached)
    finite_count = int(finite_mask.sum().item())
    total_count = x_detached.numel()
    nan_count = int(torch.isnan(x_detached).sum().item())
    inf_count = int(torch.isinf(x_detached).sum().item())

    flat = x_detached.reshape(-1)
    step = max(flat.numel() // 262144, 1)
    sample = flat[::step].float()
    sample = sample[torch.isfinite(sample)]
    if sample.numel() > 0:
        min_val = float(sample.min().item())
        max_val = float(sample.max().item())
        mean_val = float(sample.mean().item())
        stats = f"min={min_val:.6g} max={max_val:.6g} mean={mean_val:.6g}"
    else:
        stats = "min=nan max=nan mean=nan"
    return (
        f"{name}: shape={tuple(x_detached.shape)} dtype={x_detached.dtype} "
        f"finite={finite_count}/{total_count} nan={nan_count} inf={inf_count} {stats}"
    )


def _ensure_finite_tensors(logger: logging.Logger, stage: str, tensors: dict):
    bad_names = []
    for name, value in tensors.items():
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            bad_names.append(name)
    if not bad_names:
        return

    logger.error(f"Non-finite tensor(s) detected at {stage}: {', '.join(bad_names)}")
    for name, value in tensors.items():
        if isinstance(value, torch.Tensor):
            logger.error(_tensor_debug_summary(name, value))
    raise RuntimeError(f"Non-finite tensor(s) detected at {stage}: {', '.join(bad_names)}")


def _peek_loader_batch(loader: DataLoader):
    try:
        return next(iter(loader))
    except StopIteration:
        dataset = loader.dataset
        if len(dataset) == 0:
            raise ValueError("Dataset is empty, cannot inspect startup batch")
        sample = dataset[0]
        if isinstance(sample, (list, tuple)):
            x, y = sample
            return x.unsqueeze(0), y.unsqueeze(0)
        return sample.unsqueeze(0)


def _json_safe(obj):
    """Replace NaN/Inf with null so the report is strict-JSON readable."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def append_metrics_row(csv_path: str, row: dict):
    fieldnames = [
        "epoch",
        "train_seg",
        "train_adv_G",
        "train_adv_D",
        "train_consist",
        "val_mean_dice",
        "val_mean_iou",
        "val_mean_precision",
        "val_mean_recall",
        "val_dice_liver",
        "val_dice_tumor",
    ]
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def inspect_startup_batches(
    source_loader: DataLoader,
    target_loader: DataLoader,
    val_loader: DataLoader,
    logger: logging.Logger,
    cfg: Config,
    eval_name: str = "MRI val",
):
    source_batch = _peek_loader_batch(source_loader)
    if not isinstance(source_batch, (list, tuple)) or len(source_batch) != 2:
        raise ValueError("Source loader must return (image, label)")
    x_s, y_s = source_batch
    if x_s.dim() != 5 or y_s.dim() != 4:
        raise ValueError(f"Unexpected source batch shapes: x={tuple(x_s.shape)}, y={tuple(y_s.shape)}")
    src_min, src_max = _tensor_range(x_s)
    logger.info(
        f"Startup check | MRI source batch x={tuple(x_s.shape)} y={tuple(y_s.shape)} "
        f"x_range=({src_min:.4f}, {src_max:.4f}) labels={_label_histogram(y_s, cfg.num_classes)}"
    )

    target_batch = _peek_loader_batch(target_loader)
    x_t = target_batch[0] if isinstance(target_batch, (list, tuple)) else target_batch
    if x_t.dim() != 5:
        raise ValueError(f"Unexpected target batch shape: x={tuple(x_t.shape)}")
    tgt_min, tgt_max = _tensor_range(x_t)
    logger.info(
        f"Startup check | CT target batch x={tuple(x_t.shape)} "
        f"x_range=({tgt_min:.4f}, {tgt_max:.4f})"
    )

    val_batch = _peek_loader_batch(val_loader)
    if not isinstance(val_batch, (list, tuple)) or len(val_batch) != 2:
        raise ValueError("Validation loader must return (image, label)")
    x_v, y_v = val_batch
    if x_v.dim() != 5 or y_v.dim() != 4:
        raise ValueError(f"Unexpected validation batch shapes: x={tuple(x_v.shape)}, y={tuple(y_v.shape)}")
    val_min, val_max = _tensor_range(x_v)
    logger.info(
        f"Startup check | {eval_name} batch x={tuple(x_v.shape)} y={tuple(y_v.shape)} "
        f"x_range=({val_min:.4f}, {val_max:.4f}) labels={_label_histogram(y_v, cfg.num_classes)}"
    )


# ─── EMA pseudo-label generation ──────────────────────────────────────────────

@torch.no_grad()
def generate_pseudo_labels(
    ema_model: DSFCMGN,
    x_t: torch.Tensor,
    amp_enabled: bool = False,
) -> torch.Tensor:
    """
    Generate one-hot pseudo-labels for target-domain images using the EMA model.
    Returns: (B, num_classes, H, W, D) float tensor.
    """
    with torch.cuda.amp.autocast(enabled=amp_enabled):
        out = ema_model(x_t)
        probs = F.softmax(out["logits"], dim=1)
        pseudo = F.one_hot(probs.argmax(dim=1),
                           num_classes=ema_model.num_classes)
    return pseudo.permute(0, 4, 1, 2, 3).float()


# ─── Training loop ────────────────────────────────────────────────────────────

def train_one_epoch(
    model:          DSFCMGN,
    ema_model:      DSFCMGN,
    source_loader:  DataLoader,
    target_loader:  DataLoader,
    opt_enc:        torch.optim.Optimizer,
    opt_disc:       torch.optim.Optimizer,
    loss_fn:        TotalLoss,
    cfmix:          MedCFMix,
    device:         torch.device,
    epoch:          int,
    logger:         logging.Logger,
    cfg:            Config,
    scaler:         torch.cuda.amp.GradScaler,
) -> dict:
    model.train()
    ema_model.eval()
    amp_enabled = bool(getattr(cfg, "use_amp", False) and device.type == "cuda")

    target_iter = cycle(target_loader)
    n_steps = len(source_loader)
    accum = max(int(getattr(cfg, "grad_accum_steps", 1)), 1)
    opt_enc.zero_grad(set_to_none=True)
    opt_disc.zero_grad(set_to_none=True)

    total_seg = total_adv_G = total_adv_D = total_consist = 0.0
    n_batches = 0

    for batch_idx, (x_s, y_s) in enumerate(source_loader):
        x_s = x_s.to(device)
        y_s = y_s.to(device)
        is_step = ((batch_idx + 1) % accum == 0) or (batch_idx + 1 == n_steps)

        # Fetch unpaired target batch
        x_t = next(target_iter).to(device)

        # ── Med-CFMix augmentation ────────────────────────────────────────────
        x_s_aug, y_s_aug = cfmix(x_s, y_s, x_t)
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("x_s", x_s))
            logger.info(_tensor_debug_summary("y_s", y_s.float()))
            logger.info(_tensor_debug_summary("x_t", x_t))
            logger.info(_tensor_debug_summary("x_s_aug", x_s_aug))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} post_cfmix",
            tensors={
                "x_s": x_s,
                "y_s": y_s.float(),
                "x_t": x_t,
                "x_s_aug": x_s_aug,
            },
        )

        # ══ ENCODER FORWARD (source + augmented source) ══════════════════════
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            out_s = model(x_s_aug, label=y_s_aug, return_extras=True)
        logits_s = out_s["logits"]
        Z_s      = out_s["Z"]
        F_fused_s = out_s["F_fused"][0]   # coarsest fused feature for L_consist
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("logits_s", logits_s))
            logger.info(_tensor_debug_summary("Z_s", Z_s))
            logger.info(_tensor_debug_summary("F_fused_s", F_fused_s))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} source_forward",
            tensors={
                "logits_s": logits_s,
                "Z_s": Z_s,
                "F_fused_s": F_fused_s,
            },
        )

        # ── Generate pseudo-labels for target ─────────────────────────────────
        pseudo_t = generate_pseudo_labels(ema_model, x_t, amp_enabled=amp_enabled)
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("pseudo_t", pseudo_t))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} pseudo_labels",
            tensors={"pseudo_t": pseudo_t},
        )

        # ══ ENCODER FORWARD (target — for adversarial feature alignment) ═════
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            out_t = model(x_t, return_extras=True)
        Z_t   = out_t["Z"]
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("Z_t", Z_t))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} target_forward",
            tensors={"Z_t": Z_t},
        )

        # ── One-hot source label for discriminator conditioning ───────────────
        label_s_oh = F.one_hot(y_s_aug.long(), num_classes=cfg.num_classes)
        label_s_oh = label_s_oh.permute(0, 4, 1, 2, 3).float()

        # ── Resize label maps to match Z spatial resolution ───────────────────
        z_shape = Z_s.shape[2:]
        label_s_oh_z = F.interpolate(label_s_oh, size=z_shape,
                                     mode="trilinear", align_corners=False)
        pseudo_t_z   = F.interpolate(pseudo_t, size=z_shape,
                                     mode="trilinear", align_corners=False)
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("label_s_oh_z", label_s_oh_z))
            logger.info(_tensor_debug_summary("pseudo_t_z", pseudo_t_z))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} discriminator_inputs",
            tensors={
                "label_s_oh_z": label_s_oh_z,
                "pseudo_t_z": pseudo_t_z,
            },
        )
        # Only the Z-resolution copies are used from here on; release the
        # full-resolution one-hots early to lower the peak CPU memory footprint.
        del label_s_oh, pseudo_t

        # ════════════════════════════════════════════════════════════════════
        # Step A — Discriminator update  (maximise log D(z_s) + log(1-D(z_t)))
        # ════════════════════════════════════════════════════════════════════
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logit_s_disc = model.discriminate(Z_s.detach(), label_s_oh_z.detach())
            logit_t_disc = model.discriminate(Z_t.detach(), pseudo_t_z.detach())
            L_disc = loss_fn.adversarial_D(logit_s_disc, logit_t_disc)
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("logit_s_disc", logit_s_disc))
            logger.info(_tensor_debug_summary("logit_t_disc", logit_t_disc))
            logger.info(_tensor_debug_summary("L_disc", L_disc.view(1)))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} discriminator_step",
            tensors={
                "logit_s_disc": logit_s_disc,
                "logit_t_disc": logit_t_disc,
                "L_disc": L_disc.view(1),
            },
        )

        scaler.scale(L_disc / accum).backward()
        if is_step:
            scaler.step(opt_disc)

        # ════════════════════════════════════════════════════════════════════
        # Step B — Encoder update  (seg + adversarial-G + consistency)
        # ════════════════════════════════════════════════════════════════════

        # Generator adversarial: apply GRL so encoder is pushed toward domain-invariance
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logit_t_gen = model.discriminate(Z_t, pseudo_t_z, apply_grl=True)

            losses = loss_fn(
                logits    = logits_s,
                targets   = y_s_aug,
                F_fused   = F_fused_s,
                x         = x_s_aug,
                logit_t_gen = logit_t_gen,
            )
        if batch_idx == 0:
            logger.info(_tensor_debug_summary("logit_t_gen", logit_t_gen))
            logger.info(_tensor_debug_summary("loss_seg", losses["seg"].view(1)))
            logger.info(_tensor_debug_summary("loss_adv_G", losses["adv_G"].view(1)))
            logger.info(_tensor_debug_summary("loss_consist", losses["consist"].view(1)))
            logger.info(_tensor_debug_summary("loss_total", losses["total"].view(1)))
        _ensure_finite_tensors(
            logger,
            stage=f"epoch={epoch} iter={batch_idx} encoder_step",
            tensors={
                "logit_t_gen": logit_t_gen,
                "loss_seg": losses["seg"].view(1),
                "loss_adv_G": losses["adv_G"].view(1),
                "loss_consist": losses["consist"].view(1),
                "loss_total": losses["total"].view(1),
            },
        )
        scaler.scale(losses["total"] / accum).backward()
        if is_step:
            scaler.unscale_(opt_enc)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt_enc)
            scaler.update()
            opt_enc.zero_grad(set_to_none=True)
            opt_disc.zero_grad(set_to_none=True)

        # ── EMA update ────────────────────────────────────────────────────────
        DSFCMGN.ema_update(ema_model, model, decay=cfg.ema_decay)

        # ── Accumulate stats ──────────────────────────────────────────────────
        total_seg     += losses["seg"].item()
        total_adv_G   += losses["adv_G"].item()
        total_adv_D   += L_disc.item()
        total_consist += losses["consist"].item()
        n_batches     += 1

        if batch_idx % 20 == 0:
            logger.info(
                f"Epoch {epoch:03d} | Iter {batch_idx:04d}/{len(source_loader):04d} | "
                f"L_seg={losses['seg'].item():.4f}  "
                f"L_advG={losses['adv_G'].item():.4f}  "
                f"L_advD={L_disc.item():.4f}  "
                f"L_cons={losses['consist'].item():.4f}  "
                f"Total={losses['total'].item():.4f}"
            )

    return {
        "seg":     total_seg     / n_batches,
        "adv_G":   total_adv_G   / n_batches,
        "adv_D":   total_adv_D   / n_batches,
        "consist": total_consist / n_batches,
    }


def compute_segmentation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    eps: float = 1e-8,
    valid_classes: list | None = None,
) -> dict:
    """Per-class Dice / IoU / Precision / Recall.

    Two aggregations are returned for every class:

    * ``*_per_class``       — mean over *all* samples (empty GT/pred counts as 1)
    * ``*_per_class_valid`` — mean over the samples where the GT contains that
      class.  For the tumour class this is the ``tumor_dice_valid_only`` value
      required by the protocol: tumour-negative volumes carry no tumour DSC and
      must not be folded into its mean.
    """
    dice_sum = torch.zeros(num_classes, device=pred.device)
    iou_sum = torch.zeros(num_classes, device=pred.device)
    precision_sum = torch.zeros(num_classes, device=pred.device)
    recall_sum = torch.zeros(num_classes, device=pred.device)
    n_samples = pred.shape[0]

    pred_flat = pred.view(pred.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)

    dice_per_sample = torch.zeros(num_classes, n_samples, device=pred.device)
    iou_per_sample = torch.zeros(num_classes, n_samples, device=pred.device)
    precision_per_sample = torch.zeros(num_classes, n_samples, device=pred.device)
    recall_per_sample = torch.zeros(num_classes, n_samples, device=pred.device)
    present = torch.zeros(num_classes, n_samples, dtype=torch.bool, device=pred.device)

    for c in range(num_classes):
        pred_c = (pred_flat == c).float()
        target_c = (target_flat == c).float()

        tp = (pred_c * target_c).sum(dim=1)
        pred_sum = pred_c.sum(dim=1)
        target_sum = target_c.sum(dim=1)
        fp = pred_sum - tp
        fn = target_sum - tp

        dice = (2.0 * tp + eps) / (pred_sum + target_sum + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)

        dice_per_sample[c] = dice
        iou_per_sample[c] = iou
        precision_per_sample[c] = precision
        recall_per_sample[c] = recall
        present[c] = target_sum > 0

        dice_sum[c] += dice.sum()
        iou_sum[c] += iou.sum()
        precision_sum[c] += precision.sum()
        recall_sum[c] += recall.sum()

    dice_per_class = dice_sum / max(n_samples, 1)
    iou_per_class = iou_sum / max(n_samples, 1)
    precision_per_class = precision_sum / max(n_samples, 1)
    recall_per_class = recall_sum / max(n_samples, 1)

    n_valid = present.sum(dim=1)
    dice_valid = torch.zeros(num_classes, device=pred.device)
    iou_valid = torch.zeros(num_classes, device=pred.device)
    precision_valid = torch.zeros(num_classes, device=pred.device)
    recall_valid = torch.zeros(num_classes, device=pred.device)
    for c in range(num_classes):
        if n_valid[c] > 0:
            dice_valid[c] = dice_per_sample[c][present[c]].mean()
            iou_valid[c] = iou_per_sample[c][present[c]].mean()
            precision_valid[c] = precision_per_sample[c][present[c]].mean()
            recall_valid[c] = recall_per_sample[c][present[c]].mean()

    selected = list(valid_classes) if valid_classes is not None else list(range(1, num_classes))
    sel = torch.tensor(selected, device=pred.device, dtype=torch.long)

    return {
        "mean_dice": dice_per_class[sel].mean().item(),
        "mean_iou": iou_per_class[sel].mean().item(),
        "mean_precision": precision_per_class[sel].mean().item(),
        "mean_recall": recall_per_class[sel].mean().item(),
        "mean_dice_valid": dice_valid[sel].mean().item(),
        "dice_per_class": dice_per_class.cpu().tolist(),
        "iou_per_class": iou_per_class.cpu().tolist(),
        "precision_per_class": precision_per_class.cpu().tolist(),
        "recall_per_class": recall_per_class.cpu().tolist(),
        "dice_per_class_valid": dice_valid.cpu().tolist(),
        "iou_per_class_valid": iou_valid.cpu().tolist(),
        "precision_per_class_valid": precision_valid.cpu().tolist(),
        "recall_per_class_valid": recall_valid.cpu().tolist(),
        "n_valid_per_class": [int(v) for v in n_valid.cpu().tolist()],
        "valid_mask": [bool(v) for v in present.any(dim=1).cpu().tolist()],
        "tumor_dice_valid_only": (
            float(dice_valid[2].item()) if num_classes > 2 else float("nan")
        ),
        "n_samples": int(n_samples),
    }


# ─── Validation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model:   DSFCMGN,
    loader:  DataLoader,
    device:  torch.device,
    num_classes: int,
) -> dict:
    """Patch-level validation (used for checkpoint selection on source val)."""
    model.eval()
    dice_sum = torch.zeros(num_classes, device=device)
    iou_sum = torch.zeros(num_classes, device=device)
    precision_sum = torch.zeros(num_classes, device=device)
    recall_sum = torch.zeros(num_classes, device=device)
    dice_valid_sum = torch.zeros(num_classes, device=device)
    iou_valid_sum = torch.zeros(num_classes, device=device)
    precision_valid_sum = torch.zeros(num_classes, device=device)
    recall_valid_sum = torch.zeros(num_classes, device=device)
    n_valid_sum = torch.zeros(num_classes, device=device)
    n_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        out    = model(x)
        probs  = F.softmax(out["logits"], dim=1)
        pred   = probs.argmax(dim=1)   # (B, H, W, D)
        batch_metrics = compute_segmentation_metrics(pred, y, num_classes)
        bsz = x.shape[0]
        dice_sum += torch.tensor(batch_metrics["dice_per_class"], device=device) * bsz
        iou_sum += torch.tensor(batch_metrics["iou_per_class"], device=device) * bsz
        precision_sum += torch.tensor(batch_metrics["precision_per_class"], device=device) * bsz
        recall_sum += torch.tensor(batch_metrics["recall_per_class"], device=device) * bsz

        n_valid = torch.tensor(batch_metrics["n_valid_per_class"], device=device, dtype=torch.float32)
        n_valid_sum += n_valid
        if n_valid.sum() > 0:
            dice_valid_sum += torch.tensor(batch_metrics["dice_per_class_valid"], device=device) * n_valid
            iou_valid_sum += torch.tensor(batch_metrics["iou_per_class_valid"], device=device) * n_valid
            precision_valid_sum += torch.tensor(batch_metrics["precision_per_class_valid"], device=device) * n_valid
            recall_valid_sum += torch.tensor(batch_metrics["recall_per_class_valid"], device=device) * n_valid
        n_samples += bsz

    dice_per_class = dice_sum / max(n_samples, 1)
    iou_per_class = iou_sum / max(n_samples, 1)
    precision_per_class = precision_sum / max(n_samples, 1)
    recall_per_class = recall_sum / max(n_samples, 1)
    denom = n_valid_sum.clamp(min=1.0)
    dice_per_class_valid = dice_valid_sum / denom
    iou_per_class_valid = iou_valid_sum / denom
    precision_per_class_valid = precision_valid_sum / denom
    recall_per_class_valid = recall_valid_sum / denom
    selected = list(range(1, num_classes)) if num_classes > 1 else [0]
    sel = torch.tensor(selected, device=device, dtype=torch.long)
    return {
        "mean_dice":      dice_per_class[sel].mean().item(),
        "mean_iou":       iou_per_class[sel].mean().item(),
        "mean_precision": precision_per_class[sel].mean().item(),
        "mean_recall":    recall_per_class[sel].mean().item(),
        "mean_dice_valid": dice_per_class_valid[sel].mean().item(),
        "dice_per_class": dice_per_class.cpu().tolist(),
        "iou_per_class": iou_per_class.cpu().tolist(),
        "precision_per_class": precision_per_class.cpu().tolist(),
        "recall_per_class": recall_per_class.cpu().tolist(),
        "dice_per_class_valid": dice_per_class_valid.cpu().tolist(),
        "iou_per_class_valid": iou_per_class_valid.cpu().tolist(),
        "precision_per_class_valid": precision_per_class_valid.cpu().tolist(),
        "recall_per_class_valid": recall_per_class_valid.cpu().tolist(),
        "n_valid_per_class": [int(v) for v in n_valid_sum.cpu().tolist()],
        "tumor_dice_valid_only": (
            float(dice_per_class_valid[2].item()) if num_classes > 2 else float("nan")
        ),
        "n_samples": int(n_samples),
    }


# ─── Full-volume evaluation (test protocol) ───────────────────────────────────

def _window_starts(size: int, patch: int, stride: int) -> list:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, max(int(stride), 1)))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def _blend_window(shape) -> np.ndarray:
    """Separable Hann window used to blend overlapping sliding-window logits."""
    axes = [np.hanning(n).astype(np.float32) if n > 1 else np.ones(1, np.float32) for n in shape]
    window = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return np.maximum(window, 1e-3)


@torch.no_grad()
def predict_volume_sliding(
    model: DSFCMGN,
    image: np.ndarray,
    patch_size,
    stride,
    num_classes: int,
    device: torch.device,
    amp_enabled: bool = False,
    infer_batch: int = 1,
    return_prob: bool = False,
):
    """Sliding-window inference over one full ``(H, W, D)`` volume.

    Returns the argmax label map, or ``(pred, prob)`` when ``return_prob`` is
    set (``prob`` has shape ``(num_classes, H, W, D)``).
    """
    model.eval()
    patch = tuple(int(p) for p in patch_size)
    stride = tuple(int(s) for s in stride)
    H, W, D = image.shape
    padded_shape = tuple(max(n, p) for n, p in zip((H, W, D), patch))

    padded = np.zeros(padded_shape, dtype=np.float32)
    padded[:H, :W, :D] = image

    prob = np.zeros((num_classes, *padded_shape), dtype=np.float32)
    weight = np.zeros(padded_shape, dtype=np.float32)
    window = _blend_window(patch)

    starts = [_window_starts(padded_shape[i], patch[i], stride[i]) for i in range(3)]
    coords = [(h, w, d) for h in starts[0] for w in starts[1] for d in starts[2]]

    batch, batch_coords = [], []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(device)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(x)["logits"]
        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        for k, (h, w, d) in enumerate(batch_coords):
            sl = (slice(None), slice(h, h + patch[0]), slice(w, w + patch[1]), slice(d, d + patch[2]))
            prob[sl] += probs[k] * window
            weight[h:h + patch[0], w:w + patch[1], d:d + patch[2]] += window
        batch.clear()
        batch_coords.clear()

    for (h, w, d) in coords:
        batch.append(np.ascontiguousarray(padded[h:h + patch[0], w:w + patch[1], d:d + patch[2]]))
        batch_coords.append((h, w, d))
        if len(batch) >= max(int(infer_batch), 1):
            flush()
    flush()

    pred = prob.argmax(axis=0)
    if return_prob:
        prob = prob / np.maximum(weight[None], 1e-6)
        return pred[:H, :W, :D], prob[:, :H, :W, :D]
    return pred[:H, :W, :D]


def _crop_start_for_organ(label: np.ndarray, patch_size) -> tuple:
    """Deterministic crop start centred on the annotated organ (liver+tumour)."""
    coords = np.argwhere(label > 0)
    if coords.size == 0:
        return tuple(max((n - p) // 2, 0) for n, p in zip(label.shape, patch_size))
    centre = np.round(coords.mean(axis=0)).astype(int)
    return tuple(
        int(np.clip(centre[d] - patch_size[d] // 2, 0, max(label.shape[d] - patch_size[d], 0)))
        for d in range(3)
    )


@torch.no_grad()
def evaluate_dataset(
    model: DSFCMGN,
    dataset,
    device: torch.device,
    num_classes: int,
    patch_size=None,
    stride=None,
    mode: str = "full",
    amp_enabled: bool = False,
    infer_batch: int = 1,
    max_cases: int | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Case-level evaluation on a labelled dataset.

    ``mode="full"`` runs sliding-window inference over each whole volume and is
    the protocol evaluation. ``mode="organ"`` evaluates one deterministic crop
    centred on the annotated organ (fast CPU proxy), and ``mode="patch"`` uses
    the body-centred crop (smoke test only).
    """
    patch_size = tuple(int(p) for p in (patch_size if patch_size is not None else dataset.patch_size))
    stride = tuple(int(s) for s in (stride if stride is not None else [max(p // 2, 1) for p in patch_size]))
    n_cases = len(dataset) if max_cases is None else min(len(dataset), max_cases)

    records = []
    for index in range(n_cases):
        case_id = dataset.case_ids[index]
        image, label = dataset.load_volume(index)
        if label is None:
            raise RuntimeError(f"Evaluation case {case_id} has no label")
        if image.shape != label.shape:
            raise ValueError(f"Case {case_id}: image {image.shape} vs label {label.shape}")

        if mode == "full":
            pred = predict_volume_sliding(
                model, image, patch_size, stride, num_classes, device,
                amp_enabled=amp_enabled, infer_batch=infer_batch,
            )
            eval_label = label
        elif mode == "organ":
            start = _crop_start_for_organ(label, patch_size)
            sl = tuple(slice(s, s + p) for s, p in zip(start, patch_size))
            crop_img = image[sl]
            crop_lab = label[sl]
            patch_img = np.zeros(patch_size, dtype=np.float32)
            patch_lab = np.zeros(patch_size, dtype=np.uint8)
            patch_img[:crop_img.shape[0], :crop_img.shape[1], :crop_img.shape[2]] = crop_img
            patch_lab[:crop_lab.shape[0], :crop_lab.shape[1], :crop_lab.shape[2]] = crop_lab
            x_t = torch.from_numpy(patch_img).unsqueeze(0).unsqueeze(0).to(device)
            out = model(x_t)
            pred = out["logits"].argmax(dim=1)[0].cpu().numpy()
            eval_label = patch_lab
        else:
            patch_item = dataset[index]
            x_item, y_item = patch_item
            out = model(x_item.unsqueeze(0).to(device))
            pred = out["logits"].argmax(dim=1)[0].cpu().numpy()
            eval_label = y_item.numpy()

        metrics = compute_segmentation_metrics(
            torch.from_numpy(pred.astype(np.int64)).unsqueeze(0),
            torch.from_numpy(eval_label.astype(np.int64)).unsqueeze(0),
            num_classes,
        )
        record = {
            "case": int(case_id),
            "tumor_positive_volume": bool((label == 2).any()),
            "tumor_positive_eval": bool((eval_label == 2).any()),
            "dice_per_class": metrics["dice_per_class"],
            "iou_per_class": metrics["iou_per_class"],
            "precision_per_class": metrics["precision_per_class"],
            "recall_per_class": metrics["recall_per_class"],
        }
        records.append(record)
        if logger is not None:
            logger.info(
                f"  [eval] case {case_id:>3d} tumor={int(record['tumor_positive_volume'])} "
                f"liver_dice={record['dice_per_class'][1]:.4f} "
                f"tumor_dice={record['dice_per_class'][2] if num_classes > 2 else float('nan'):.4f}"
            )

    def _mean(key: str, class_index: int, only: list | None = None) -> float:
        subset = records if only is None else only
        if not subset:
            return float("nan")
        return float(np.mean([r[key][class_index] for r in subset]))

    tumor_pos_eval = [r for r in records if r["tumor_positive_eval"]]
    tumor_neg_eval = [r for r in records if not r["tumor_positive_eval"]]

    valid_pair = [
        v for v in (_mean("dice_per_class", 1, tumor_pos_eval),
                    _mean("dice_per_class", 2, tumor_pos_eval))
        if np.isfinite(v)
    ]
    result = {
        "n_test_total": int(len(records)),
        "n_tumor_positive": int(sum(r["tumor_positive_volume"] for r in records)),
        "n_tumor_negative": int(len(records) - sum(r["tumor_positive_volume"] for r in records)),
        "n_tumor_positive_evaluated": int(len(tumor_pos_eval)),
        "n_tumor_negative_evaluated": int(len(tumor_neg_eval)),
        "eval_mode": mode,
        "patch_size": list(patch_size),
        "stride": list(stride),
        "dice_per_class": [_mean("dice_per_class", c) for c in range(num_classes)],
        "iou_per_class": [_mean("iou_per_class", c) for c in range(num_classes)],
        "precision_per_class": [_mean("precision_per_class", c) for c in range(num_classes)],
        "recall_per_class": [_mean("recall_per_class", c) for c in range(num_classes)],
        "dice_liver_valid_only": _mean("dice_per_class", 1, tumor_pos_eval),
        "iou_liver_valid_only": _mean("iou_per_class", 1, tumor_pos_eval),
        "precision_liver_valid_only": _mean("precision_per_class", 1, tumor_pos_eval),
        "recall_liver_valid_only": _mean("recall_per_class", 1, tumor_pos_eval),
        "tumor_dice_valid_only": _mean("dice_per_class", 2, tumor_pos_eval),
        "tumor_iou_valid_only": _mean("iou_per_class", 2, tumor_pos_eval),
        "tumor_precision_valid_only": _mean("precision_per_class", 2, tumor_pos_eval),
        "tumor_recall_valid_only": _mean("recall_per_class", 2, tumor_pos_eval),
        "mean_dice_valid": float(np.mean(valid_pair)) if valid_pair else float("nan"),
        "cases": records,
    }
    return result


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_experiment(cfg, seed: int, args, device: torch.device) -> dict:
    """Train one (protocol, seed) run and evaluate the selected checkpoint."""
    cfg.seed = seed
    set_seed(seed)
    if device.type == "cpu":
        torch.set_num_threads(int(getattr(cfg, "num_threads", 0) or 1))
    logger = get_logger(cfg.log_dir)

    logger.info("=" * 78)
    logger.info(f"Protocol={cfg.protocol}  seed={seed}  device={device}")
    logger.info(
        f"patch={tuple(cfg.patch_size)}  spacing={tuple(cfg.target_spacing)}  "
        f"batch={cfg.batch_size} x accum={cfg.grad_accum_steps}  epochs={cfg.num_epochs}"
    )
    logger.info("=" * 78)

    # ── Datasets ──────────────────────────────────────────────────────────────
    splits = build_splits(cfg, smoke=args.smoke, logger=logger)
    src_train = splits["source_train"]
    src_val = splits["source_val"]
    tgt_train = splits["target_train"]
    tgt_test = splits["target_test"]
    logger.info(
        f"Loaded datasets | source train={len(src_train)}  source val={len(src_val)}  "
        f"target adapt={len(tgt_train)}  target test={len(tgt_test)}"
    )

    source_loader = DataLoader(src_train, batch_size=cfg.batch_size,
                               shuffle=True,  num_workers=cfg.num_workers,
                               pin_memory=True, drop_last=len(src_train) > cfg.batch_size)
    target_loader = DataLoader(tgt_train, batch_size=cfg.batch_size,
                               shuffle=True,  num_workers=cfg.num_workers,
                               pin_memory=True, drop_last=len(tgt_train) > cfg.batch_size)
    val_loader    = DataLoader(src_val,   batch_size=1,
                               shuffle=False, num_workers=cfg.num_workers)
    inspect_startup_batches(source_loader, target_loader, val_loader, logger, cfg,
                            eval_name="ATLAS val")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DSFCMGN(
        in_channels          = cfg.in_channels,
        num_classes          = cfg.num_classes,
        base_channels        = cfg.base_channels,
        num_levels           = cfg.num_levels,
        f_th                 = cfg.f_th,
        density_ratio        = cfg.density_ratio,
        freq_embed_channels  = cfg.freq_embed_channels,
        proj_ratio           = cfg.proj_ratio,
        with_discriminator   = True,
    ).to(device)

    ema_model = DSFCMGN.build_ema(model)
    ema_model.to(device)

    # ── Optimisers ────────────────────────────────────────────────────────────
    # All modules are built eagerly, so we can collect params directly.
    disc_params    = list(model.disc.parameters()) if model.disc is not None else []
    disc_param_ids = {id(p) for p in disc_params}
    enc_params     = [p for p in model.parameters()
                      if id(p) not in disc_param_ids and p.requires_grad]

    opt_enc  = torch.optim.AdamW(enc_params,  lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_disc = torch.optim.AdamW(disc_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.use_amp and device.type == "cuda"))

    sched_enc  = CosineAnnealingLR(opt_enc,  T_max=cfg.num_epochs, eta_min=1e-6)
    sched_disc = CosineAnnealingLR(opt_disc, T_max=cfg.num_epochs, eta_min=1e-6)

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss_fn = TotalLoss(
        lambda_adv     = cfg.lambda_adv,
        lambda_consist = cfg.lambda_consist,
        mawt_module    = model.mawt,   # used for L_consist exact W_low computation
    )

    # ── Augmentation ──────────────────────────────────────────────────────────
    cfmix = MedCFMix(alpha=cfg.cfmix_alpha, prob=cfg.cfmix_prob)

    # ── Training loop ─────────────────────────────────────────────────────────
    logger.info(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    logger.info(f"  Encoder: {sum(p.numel() for p in enc_params):,}  "
                f"Disc: {sum(p.numel() for p in disc_params):,}")
    logger.info(f"AMP enabled: {bool(cfg.use_amp and device.type == 'cuda')}")

    best_dice = -1.0
    epochs = cfg.num_epochs
    metrics_csv_path = os.path.join(cfg.log_dir, "metrics.csv")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        stats = train_one_epoch(
            model, ema_model, source_loader, target_loader,
            opt_enc, opt_disc, loss_fn, cfmix, device, epoch, logger, cfg, scaler,
        )
        sched_enc.step()
        sched_disc.step()
        val_stats = None

        logger.info(
            f"[Epoch {epoch:03d}] avg  seg={stats['seg']:.4f}  "
            f"adv_G={stats['adv_G']:.4f}  adv_D={stats['adv_D']:.4f}  "
            f"consist={stats['consist']:.4f}  ({time.time() - epoch_start:.0f}s)"
        )

        if epoch == 1:
            label_reads = int(getattr(tgt_train, "label_reads", 0))
            if label_reads != 0:
                raise RuntimeError(
                    f"Adaptation pool leaked {label_reads} labels during training"
                )
            logger.info(
                f"Label-leak check | target adapt label_reads={label_reads} "
                f"(include_label={tgt_train.include_label}, expected 0)"
            )

        if epoch % cfg.val_every == 0 or epoch == epochs:
            val_stats = validate(model, val_loader, device, cfg.num_classes)
            logger.info(
                f"[Val   {epoch:03d}] mean_dice={val_stats['mean_dice']:.4f}  "
                f"mean_iou={val_stats['mean_iou']:.4f}  "
                f"mean_precision={val_stats['mean_precision']:.4f}  "
                f"mean_recall={val_stats['mean_recall']:.4f}  "
                f"dice_per_class={[f'{v:.4f}' for v in val_stats['dice_per_class']]}"
            )
            if val_stats["mean_dice"] > best_dice:
                best_dice = val_stats["mean_dice"]
                ckpt_path = os.path.join(cfg.ckpt_dir, "best_model.pth")
                torch.save({
                    "epoch":      epoch,
                    "model":      model.state_dict(),
                    "ema_model":  ema_model.state_dict(),
                    "opt_enc":    opt_enc.state_dict(),
                    "opt_disc":   opt_disc.state_dict(),
                    "best_dice":  best_dice,
                }, ckpt_path)
                with open(os.path.join(cfg.log_dir, "best_val_metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(_json_safe({"epoch": epoch, **val_stats}), f, indent=2)
                logger.info(f"  ✓ New best model saved  (dice={best_dice:.4f})")

        append_metrics_row(metrics_csv_path, {
            "epoch": epoch,
            "train_seg": stats["seg"],
            "train_adv_G": stats["adv_G"],
            "train_adv_D": stats["adv_D"],
            "train_consist": stats["consist"],
            "val_mean_dice": "" if val_stats is None else val_stats["mean_dice"],
            "val_mean_iou": "" if val_stats is None else val_stats["mean_iou"],
            "val_mean_precision": "" if val_stats is None else val_stats["mean_precision"],
            "val_mean_recall": "" if val_stats is None else val_stats["mean_recall"],
            "val_dice_liver": "" if val_stats is None else val_stats["dice_per_class"][1],
            "val_dice_tumor": "" if val_stats is None else val_stats["dice_per_class"][2],
        })

        if epoch % cfg.save_every == 0:
            ckpt_path = os.path.join(cfg.ckpt_dir, f"epoch_{epoch:03d}.pth")
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "ema_model": ema_model.state_dict(),
            }, ckpt_path)

    logger.info(f"Training complete.  Best source-val mean-Dice: {best_dice:.4f}")
    logger.info(f"Training traces saved to: {os.path.join(cfg.log_dir, 'train.log')}")
    logger.info(f"Structured metrics saved to: {metrics_csv_path}")

    # ── Final evaluation on the held-out LiTS test set ───────────────────────
    test_metrics = None
    if not args.skip_final_test:
        ckpt_path = os.path.join(cfg.ckpt_dir, "best_model.pth")
        if not os.path.exists(ckpt_path):
            logger.warning("No best checkpoint found, skipping final test evaluation")
        else:
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint["model"])
            logger.info(
                f"Evaluating best checkpoint (epoch {checkpoint.get('epoch')}) on "
                f"target test ({len(tgt_test)} cases, mode={args.eval_mode}) ..."
            )
            test_metrics = evaluate_dataset(
                model, tgt_test, device, cfg.num_classes,
                stride=args.eval_stride,
                mode=args.eval_mode,
                amp_enabled=bool(cfg.use_amp and device.type == "cuda"),
                infer_batch=args.infer_batch,
                max_cases=args.eval_limit,
                logger=logger,
            )
            test_metrics.update({
                "checkpoint": ckpt_path,
                "state_key": "model",
                "protocol": cfg.protocol,
                "seed": seed,
                "epoch": checkpoint.get("epoch"),
                "best_source_val_dice": best_dice,
            })
            report_path = os.path.join(cfg.log_dir, "test_metrics.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(_json_safe(test_metrics), f, indent=2)
            logger.info(
                f"[Test] n={test_metrics['n_test_total']} "
                f"tumor_pos={test_metrics['n_tumor_positive']} "
                f"tumor_neg={test_metrics['n_tumor_negative']}"
            )
            logger.info(
                f"[Test] dice_per_class={[f'{v:.4f}' for v in test_metrics['dice_per_class']]} "
                f"tumor_dice_valid_only={test_metrics['tumor_dice_valid_only']:.4f}"
            )
            logger.info(f"Test metrics saved to: {report_path}")

    return {"best_dice": best_dice, "test_metrics": test_metrics}


def main(args):
    cfg = Config()

    if args.protocol:
        cfg.protocol = args.protocol
    if args.patch_size:
        cfg.patch_size = tuple(int(p) for p in args.patch_size)
    if args.batch_size:
        cfg.batch_size = int(args.batch_size)
    if args.grad_accum:
        cfg.grad_accum_steps = int(args.grad_accum)
    if args.epochs:
        cfg.num_epochs = int(args.epochs)
    if args.num_workers is not None:
        cfg.num_workers = int(args.num_workers)
    if args.threads is not None:
        cfg.num_threads = int(args.threads)
    if args.no_amp:
        cfg.use_amp = False
    if args.smoke:
        cfg.num_epochs = 2
        cfg.batch_size = 1
        cfg.grad_accum_steps = 1
        cfg.val_every = 1
        # Smoke runs only check wiring/shapes; keep them small and fast.
        if not args.patch_size:
            cfg.patch_size = (64, 64, 32)

    if args.eval_mode is None:
        args.eval_mode = "patch" if args.smoke else "full"

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    if args.seeds:
        seeds = [int(s) for s in args.seeds]
    else:
        seeds = [int(args.seed) if args.seed is not None else int(cfg.seed)]

    results = {}
    for seed in seeds:
        run_name = f"{cfg.protocol}_seed{seed}"
        if args.tag:
            run_name = f"{run_name}_{args.tag}"
        cfg.log_dir = os.path.join("logs", run_name)
        cfg.ckpt_dir = os.path.join("checkpoints", run_name)
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.ckpt_dir, exist_ok=True)

        with open(os.path.join(cfg.log_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "protocol": cfg.protocol,
                "seed": seed,
                "patch_size": list(cfg.patch_size),
                "target_spacing": list(cfg.target_spacing),
                "batch_size": cfg.batch_size,
                "grad_accum_steps": cfg.grad_accum_steps,
                "num_epochs": cfg.num_epochs,
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
                "lambda_adv": cfg.lambda_adv,
                "lambda_consist": cfg.lambda_consist,
                "cfmix_alpha": cfg.cfmix_alpha,
                "cfmix_prob": cfg.cfmix_prob,
                "atlas_split": cfg.atlas_split_json,
                "lits_split": cfg.lits_split_json,
                "smoke": bool(args.smoke),
            }, f, indent=2)

        results[run_name] = run_experiment(cfg, seed, args, device)

    for run_name, result in results.items():
        tm = result["test_metrics"]
        if tm is None:
            print(f"{run_name}: best_source_val_dice={result['best_dice']:.4f} (no test eval)")
            continue
        print(
            f"{run_name}: best_source_val_dice={result['best_dice']:.4f}  "
            f"test liver_dice={tm['dice_per_class'][1]:.4f}  "
            f"tumor_dice_valid_only={tm['tumor_dice_valid_only']:.4f}"
        )


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DSF-CMGN (ATLAS MRI -> LiTS CT UDA)")
    parser.add_argument("--protocol", type=str, default=None,
                        choices=["atlas_lits", "crc_lits"],
                        help="Data protocol (default: Config.protocol)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Single random seed (default: Config.seed)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run several seeds sequentially, e.g. --seeds 42 43 44")
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix appended to the run directory name")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--patch-size", type=int, nargs=3, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU intra-op threads (default: Config.num_threads)")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision (useful if fp16 is unstable)")
    parser.add_argument("--smoke", action="store_true",
                        help="2-epoch smoke test on a small subset")
    parser.add_argument("--skip-final-test", action="store_true",
                        help="Skip the post-training test-set evaluation")
    parser.add_argument("--eval-mode", type=str, default=None,
                        choices=["full", "organ", "patch"],
                        help="'full' = sliding window over whole volume, 'organ' = liver-centred "
                             "crop, 'patch' = body-centred crop")
    parser.add_argument("--eval-stride", type=int, nargs=3, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--infer-batch", type=int, default=1)
    args = parser.parse_args()
    main(args)
