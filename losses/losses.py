"""
Multi-Task Loss Functions for DSF-CMGN
=======================================
L_total = L_seg  +  λ1 · L_adv  +  λ2 · L_consist

1. L_seg = L_dice + L_ce
   Addresses severe class imbalance in lesion segmentation.

2. L_adv  (conditional adversarial loss)
   Minimises the label-weighted average conditional H-divergence between CT
   and MRI feature distributions in the unified anatomical subspace.

3. L_consist  (anatomical consistency loss)
   L1 distance between MAWT low-frequency coefficients of the fused feature
   map F_fused and the input image x, constraining the fusion to preserve
   anatomical structure and corresponding to the ideal joint risk λ in the
   generalisation bound.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── 1. Segmentation Losses ───────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Multi-class Dice loss.
        L_dice = 1 − (2 Σ_c Σ(ŷ_c ⊙ y_c)) / (Σ_c (Σŷ_c + Σy_c) + ε)
    """

    def __init__(self, eps: float = 1e-8, softmax: bool = True):
        super().__init__()
        self.eps     = eps
        self.softmax = softmax

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, C, H, W, D)  — raw network output
            targets : (B, H, W, D)     — integer class labels  OR
                      (B, C, H, W, D)  — one-hot / soft labels
        Returns:
            scalar Dice loss
        """
        if self.softmax:
            probs = F.softmax(logits, dim=1)
        else:
            probs = logits

        # Convert integer targets to one-hot if needed
        if targets.dim() == logits.dim() - 1:
            targets_oh = F.one_hot(targets.long(), num_classes=logits.shape[1])
            targets_oh = targets_oh.permute(0, 4, 1, 2, 3).float()
        else:
            targets_oh = targets.float()

        # Flatten spatial dims
        probs_flat   = probs.flatten(2)          # (B, C, N)
        targets_flat = targets_oh.flatten(2)     # (B, C, N)

        intersection = (probs_flat * targets_flat).sum(-1)     # (B, C)
        denominator  = probs_flat.sum(-1) + targets_flat.sum(-1)  # (B, C)

        dice_per_class = (2.0 * intersection + self.eps) / (denominator + self.eps)
        return 1.0 - dice_per_class.mean()


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss (L_seg)."""

    def __init__(self, eps: float = 1e-8, ce_weight: torch.Tensor = None):
        super().__init__()
        self.dice = DiceLoss(eps=eps)
        self.ce   = nn.CrossEntropyLoss(weight=ce_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, C, H, W, D)
            targets : (B, H, W, D)  integer class labels
        """
        l_dice = self.dice(logits, targets)
        l_ce   = self.ce(logits, targets.long())
        return l_dice + l_ce


# ─── 2. Adversarial Loss ──────────────────────────────────────────────────────

class AdversarialLoss(nn.Module):
    """
    Conditional frequency-domain adversarial loss L_adv.

    Encoder / projector objective: maximise D_ω's confusion (gradient reversed
    outside via GradientReversal before calling this loss on encoder features).

    Discriminator objective: standard binary cross-entropy on source (real=1)
    and target (real=0) domain labels.

    Usage during training:
        # Discriminator step — maximise log D(z_s, y_s) + log(1 − D(z_t, ŷ_t))
        L_D = adv_loss.discriminator_loss(logit_s, logit_t)
        # Encoder step — GRL already flips gradients, so we minimise − log D(z_t, ŷ_t)
        L_G = adv_loss.generator_loss(logit_t)
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def discriminator_loss(
        self, logit_s: torch.Tensor, logit_t: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            logit_s : (B, 1) discriminator output for source (CT)
            logit_t : (B, 1) discriminator output for target (MRI)
        """
        real_labels = torch.ones_like(logit_s)
        fake_labels = torch.zeros_like(logit_t)
        loss_s = self.bce(logit_s, real_labels)
        loss_t = self.bce(logit_t, fake_labels)
        return (loss_s + loss_t) * 0.5

    def generator_loss(self, logit_t: torch.Tensor) -> torch.Tensor:
        """
        Encoder attempts to fool discriminator: target features should look
        like source (real) features.
        """
        real_labels = torch.ones_like(logit_t)
        return self.bce(logit_t, real_labels)


# ─── 3. Anatomical Consistency Loss ──────────────────────────────────────────

class ConsistencyLoss(nn.Module):
    """
    L_consist = || W_low(F_fused) − W_low(x) ||_1

    Computes the L1 distance between the low-frequency MAWT coefficients of
    the fused feature F_fused and those of the input image x, constraining
    the network to preserve global anatomical structure through fusion.

    We use a single 3-D average-pool as a lightweight proxy for the
    low-frequency MAWT coefficient (equivalent to the lowest-resolution
    approximation of the input), since MAWT is used as the actual wavelet
    module inside the model but we want a differentiable scalar loss here
    without running another full MAWT pass.

    If a MAWT module is passed in, we use it directly for an exact match
    with the paper's formulation.
    """

    def __init__(self, mawt_module=None, pool_scale: int = 8):
        super().__init__()
        self.mawt = mawt_module
        self.pool_scale = pool_scale

    def _low_freq(self, x: torch.Tensor) -> torch.Tensor:
        if self.mawt is not None:
            lows, _ = self.mawt(x)
            return lows[-1]      # W_low^L (coarsest)
        else:
            # Lightweight proxy: average pooling to 1/pool_scale resolution
            return F.avg_pool3d(
                x,
                kernel_size=self.pool_scale,
                stride=self.pool_scale,
                padding=0,
                ceil_mode=True,
            )

    def forward(
        self, F_fused: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            F_fused : (B, C, H, W, D) — fused feature map
            x       : (B, 1, H, W, D) — original input image
        """
        # Adapt channel dim of F_fused → 1 channel for comparison with x
        if F_fused.shape[1] != x.shape[1]:
            F_fused_1ch = F_fused.mean(dim=1, keepdim=True)
        else:
            F_fused_1ch = F_fused

        w_fused = self._low_freq(F_fused_1ch)
        w_input = self._low_freq(x)

        # Align spatial resolution if MAWT outputs differ due to padding
        if w_fused.shape != w_input.shape:
            w_fused = F.interpolate(w_fused, size=w_input.shape[2:],
                                    mode="trilinear", align_corners=False)

        return F.l1_loss(w_fused, w_input)


# ─── 4. Combined Total Loss ────────────────────────────────────────────────────

class TotalLoss(nn.Module):
    """
    L_total = L_seg + λ1 · L_adv + λ2 · L_consist

    λ1 = 0.1  (adversarial)
    λ2 = 0.05 (consistency)
    """

    def __init__(
        self,
        lambda_adv: float = 0.1,
        lambda_consist: float = 0.05,
        mawt_module=None,
        ce_weight: torch.Tensor = None,
    ):
        super().__init__()
        self.lambda_adv     = lambda_adv
        self.lambda_consist = lambda_consist

        self.seg_loss    = DiceCELoss(ce_weight=ce_weight)
        self.adv_loss    = AdversarialLoss()
        self.consist_loss = ConsistencyLoss(mawt_module=mawt_module)

    def seg(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.seg_loss(logits, targets)

    def adversarial_D(
        self, logit_s: torch.Tensor, logit_t: torch.Tensor
    ) -> torch.Tensor:
        return self.adv_loss.discriminator_loss(logit_s, logit_t)

    def adversarial_G(self, logit_t: torch.Tensor) -> torch.Tensor:
        return self.lambda_adv * self.adv_loss.generator_loss(logit_t)

    def consistency(
        self, F_fused: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        return self.lambda_consist * self.consist_loss(F_fused, x)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        F_fused: torch.Tensor,
        x: torch.Tensor,
        logit_t_gen: torch.Tensor = None,
    ) -> dict:
        """
        Compute all encoder-side losses (discriminator is updated separately).

        Args:
            logits      : (B, C, H, W, D) segmentation output
            targets     : (B, H, W, D)    ground-truth labels
            F_fused     : (B, C, H, W, D) coarsest fused feature for consistency
            x           : (B, 1, H, W, D) input volume
            logit_t_gen : (B, 1) discriminator output on target features
                          (after GRL; used for generator adversarial loss)

        Returns:
            dict with individual losses and 'total'
        """
        l_seg     = self.seg(logits, targets)
        l_consist = self.consistency(F_fused, x)
        l_adv_g   = self.adversarial_G(logit_t_gen) if logit_t_gen is not None \
                    else torch.tensor(0.0, device=logits.device)

        total = l_seg + l_adv_g + l_consist
        return {
            "total":    total,
            "seg":      l_seg,
            "adv_G":    l_adv_g,
            "consist":  l_consist,
        }
