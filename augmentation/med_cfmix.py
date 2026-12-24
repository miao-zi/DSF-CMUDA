"""
Med-CFMix — Medical-domain Constrained Frequency Mixing Augmentation
======================================================================
Core idea: in the frequency domain, linearly interpolate the amplitude and
phase spectra of a source CT image and a randomly sampled unlabelled target
MRI image to synthesise a plausible cross-modal training sample.

  A_mix = λ_a · A_s  +  (1 − λ_a) · A_t        λ_a ~ Beta(α, α), α=0.5
  P_mix = λ_p · P_s  +  (1 − λ_p) · P_t        λ_p ~ U(0.7, 1.0)
  x_mix = iFFT(A_mix · exp(j · P_mix))

Key anatomical safety guarantees:
  · λ_p is biased toward 1.0 (source phase dominates) so that the spatial
    layout / anatomy encoded in the phase is preserved from the CT side.
    This means x_mix shares the same segmentation label y_s as the CT image.
  · λ_a is sampled symmetrically from Beta(0.5, 0.5) to simulate a wide
    range of contrast variations (CT HU scale ↔ MRI signal range).

The mixed sample x_mix is concatenated to the mini-batch together with its
original label y_s, effectively doubling the diversity of training samples
from the data level and helping close the conditional H-divergence.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def med_cfmix_batch(
    x_s: torch.Tensor,
    x_t: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Apply Med-CFMix to a single pair (or a batch) of CT and MRI volumes.

    Args:
        x_s   : (B, C, H, W, D) — source CT images
        x_t   : (B, C, H, W, D) — target MRI images (no labels required)
                 If x_t.shape[0] != x_s.shape[0], x_t will be randomly
                 sub-sampled / repeated to match the batch dimension.
        alpha : Beta distribution parameter for amplitude interpolation

    Returns:
        x_mix : (B, C, H, W, D) — mixed image, shares labels with x_s
    """
    B = x_s.shape[0]

    # ── Match target batch size ───────────────────────────────────────────────
    if x_t.shape[0] != B:
        idx = torch.randperm(x_t.shape[0], device=x_t.device)[:B]
        if idx.shape[0] < B:
            idx = idx.repeat(B // idx.shape[0] + 1)[:B]
        x_t = x_t[idx]

    # ── 3-D FFT (operate over spatial dims) ──────────────────────────────────
    X_s = torch.fft.fftn(x_s, dim=(-3, -2, -1))   # complex (B, C, H, W, D)
    X_t = torch.fft.fftn(x_t, dim=(-3, -2, -1))

    A_s, P_s = X_s.abs(), X_s.angle()
    A_t, P_t = X_t.abs(), X_t.angle()

    # ── Sample interpolation coefficients (per sample in batch) ──────────────
    # λ_a ~ Beta(α, α)
    lambda_a = torch.tensor(
        np.random.beta(alpha, alpha, size=(B, 1, 1, 1, 1)),
        dtype=x_s.dtype, device=x_s.device,
    )
    # λ_p ~ U(0.7, 1.0)   — source CT phase dominates to preserve anatomy
    lambda_p = torch.tensor(
        np.random.uniform(0.7, 1.0, size=(B, 1, 1, 1, 1)),
        dtype=x_s.dtype, device=x_s.device,
    )

    # ── Anatomically constrained interpolation ────────────────────────────────
    A_mix = lambda_a * A_s + (1.0 - lambda_a) * A_t
    P_mix = lambda_p * P_s + (1.0 - lambda_p) * P_t

    # ── Inverse FFT → mixed spatial image ────────────────────────────────────
    X_mix = A_mix * torch.exp(1j * P_mix)
    x_mix = torch.fft.ifftn(X_mix, dim=(-3, -2, -1)).real

    return x_mix.to(dtype=x_s.dtype)


class MedCFMix:
    """
    Callable wrapper around med_cfmix_batch that can be used as a
    batch-level augmentation step inside the training loop.

    Args:
        alpha : Beta(α, α) amplitude interpolation parameter (default 0.5)
        prob  : probability of applying augmentation per call (default 0.5)
    """

    def __init__(self, alpha: float = 0.5, prob: float = 0.5):
        self.alpha = alpha
        self.prob  = prob

    def __call__(
        self,
        x_s: torch.Tensor,
        y_s: torch.Tensor,
        x_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_s : (B, C, H, W, D)        — source CT
            y_s : (B, H, W, D) or (B, C, H, W, D) — source labels
            x_t : (B_t, C, H, W, D)      — target MRI (unlabelled)

        Returns:
            x_aug : augmented batch (may include mixed samples)
            y_aug : corresponding labels
        """
        if np.random.rand() > self.prob:
            return x_s, y_s

        x_mix = med_cfmix_batch(x_s, x_t, alpha=self.alpha)

        # Concatenate mixed samples with original; labels are shared
        x_aug = torch.cat([x_s, x_mix], dim=0)
        y_aug = torch.cat([y_s, y_s],   dim=0)
        return x_aug, y_aug
