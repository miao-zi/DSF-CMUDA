"""
Anatomic-FDA Module (Anatomic-guided Frequency Domain Attention)
=================================================================
Given the unified frequency features Z produced by the FrequencyEncoder and
the deep low-frequency wavelet coefficients W_low^L from the MAWT (which
encode the coarsest global anatomy), this module:

  1. Anatomical prior embedding
     W_low^L  →  two 3×3×3 Conv3D + ReLU  →  A_pri  (anatomical feature map)

  2. Dynamic mask generation
     A_pri  →  MLP_A  →  sigmoid  →  M_A  (amplitude attention mask ∈ [0,1])
     A_pri  →  MLP_P  →  sigmoid  →  M_P  (phase     attention mask ∈ [0,1])
     The mask spatial resolution matches the frequency-domain feature Z.
     Source-domain segmentation labels are incorporated as a semantic condition
     during training so that label-correlated frequency components receive higher
     attention weights.

  3. Frequency-domain attention weighting
     A_weighted = M_A ⊙ A_Z       (element-wise, amplitude)
     P_weighted = M_P ⊙ P_Z       (element-wise, phase)

  4. Inverse-NUFFT reconstruction
     F_freq = iNUFFT(A_weighted · exp(j · P_weighted))
     → spatial-domain feature map that carries anatomy-aligned multi-modal info

  The masks M_A, M_P are also returned for consumption by the ACG module.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnatomicPriorEncoder(nn.Module):
    """
    Lightweight encoder that maps W_low^L (the coarsest MAWT coefficient)
    to a compact anatomical prior feature A_pri.

    Two 3×3×3 Conv3D + ReLU blocks, with optional channel adaptation when the
    input channel count differs from the desired output count.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, w_low_L: torch.Tensor) -> torch.Tensor:
        """
        Args:
            w_low_L: (B, C, H_L, W_L, D_L) — deepest MAWT low-freq coefficient
        Returns:
            A_pri  : (B, out_channels, H_L, W_L, D_L)
        """
        return self.net(w_low_L)


class AttentionMLP(nn.Module):
    """
    Two-layer MLP with GELU activation that generates a spatial attention
    mask from A_pri.  Output is sigmoided into [0, 1].
    """

    def __init__(self, channels: int, out_channels: int):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv3d(hidden, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, A_pri: torch.Tensor) -> torch.Tensor:
        return self.net(A_pri)


class AnatomicFDA(nn.Module):
    """
    Anatomic-guided Frequency Domain Attention module.

    Args:
        wavelet_channels : number of channels in W_low^L  (= in_channels of MAWT)
        freq_channels    : number of channels in Z (= FrequencyEncoder output K)
        prior_channels   : internal width of the anatomical prior encoder
        label_channels   : number of segmentation classes (for semantic conditioning)
    """

    def __init__(
        self,
        wavelet_channels: int,
        freq_channels: int,
        prior_channels: int = 32,
        label_channels: int = 0,
    ):
        super().__init__()
        self.freq_channels = freq_channels

        # 1. Anatomical prior encoder  W_low^L → A_pri
        self.prior_encoder = AnatomicPriorEncoder(wavelet_channels, prior_channels)

        # Optional semantic label conditioning: fuse label probability map into A_pri
        self.use_label_cond = label_channels > 0
        if self.use_label_cond:
            self.label_conv = nn.Conv3d(label_channels, prior_channels,
                                        kernel_size=1, bias=False)

        # 2. Dual MLP branches: amplitude mask and phase mask
        #    Input dim = prior_channels (+ prior_channels if label_cond is added)
        mlp_in = prior_channels * (2 if self.use_label_cond else 1)
        self.mlp_A = AttentionMLP(mlp_in, freq_channels)   # M_A
        self.mlp_P = AttentionMLP(mlp_in, freq_channels)   # M_P

        # 3. Spatial adapter: resize prior feature to match freq-domain resolution
        #    (handled at runtime via F.interpolate)

    def forward(
        self,
        w_low_L: torch.Tensor,
        Z: torch.Tensor,
        label: torch.Tensor | None = None,
    ):
        """
        Args:
            w_low_L : (B, C_wav, H_L, W_L, D_L)  — deepest MAWT low-freq coeff
            Z       : (B, K, H_f, W_f, D_f)       — unified-subspace frequency features
                      A_Z = |FFT(Z)| and P_Z = angle(FFT(Z)) are computed internally.
            label   : (B, num_cls, H_L, W_L, D_L) — one-hot segmentation label
                      (training-time semantic conditioning only)

        Returns:
            F_freq  : (B, K, H_f, W_f, D_f) — anatomy-attended spatial feature map
            M_A     : (B, K, H_f, W_f, D_f) — amplitude attention mask
            M_P     : (B, K, H_f, W_f, D_f) — phase attention mask
        """
        freq_shape = Z.shape[2:]   # (H_f, W_f, D_f)

        # ── 1. Anatomical prior embedding ───────────────────────────────────
        A_pri = self.prior_encoder(w_low_L)   # (B, C_pri, H_L, W_L, D_L)
        A_pri = F.interpolate(A_pri, size=freq_shape, mode="trilinear", align_corners=False)

        # ── 2. Semantic conditioning (optional) ────────────────────────────
        if self.use_label_cond and label is not None:
            label_feat = self.label_conv(
                F.interpolate(label.float(), size=freq_shape,
                              mode="trilinear", align_corners=False)
            )
            A_pri_in = torch.cat([A_pri, label_feat], dim=1)
        elif self.use_label_cond:
            A_pri_in = torch.cat([A_pri, torch.zeros_like(A_pri)], dim=1)
        else:
            A_pri_in = A_pri

        # ── 3. Generate attention masks from anatomical prior ───────────────────
        M_A = self.mlp_A(A_pri_in)   # (B, K, H_f, W_f, D_f)  ∈ [0,1]
        M_P = self.mlp_P(A_pri_in)   # (B, K, H_f, W_f, D_f)  ∈ [0,1]

        # ── 4. Decompose Z into amplitude + phase via 3-D FFT ──────────────────
        #    Z is real-valued (B, K, H, W, D); FFT gives A_Z = |FFT(Z)| and
        #    P_Z = angle(FFT(Z)), matching the paper: A_Z = |Z_s|, P_Z = ∠Z_s
        with torch.cuda.amp.autocast(enabled=False):
            Z_complex = torch.fft.fftn(Z.float(), dim=(-3, -2, -1), norm="ortho")
            A_Z = Z_complex.abs()
            P_Z = Z_complex.angle()

            A_weighted = M_A.float() * A_Z
            P_weighted = M_P.float() * P_Z

            X_weighted = A_weighted * torch.exp(1j * P_weighted)
            F_freq = torch.fft.ifftn(X_weighted, dim=(-3, -2, -1), norm="ortho").real

        return F_freq, M_A, M_P
