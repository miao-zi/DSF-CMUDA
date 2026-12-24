"""
Conditional Frequency-Domain Domain Discriminator  D_ω
=======================================================
A lightweight fully-convolutional 3-D discriminator that receives:
  · frequency features Z (CT → Z_s  or  MRI → Z_t) from the unified subspace
  · segmentation label information (source: y_s,  target: pseudo-label ŷ_t)

and outputs a per-voxel domain probability (CT vs MRI).

Training objective (minimax):
    max_ω  E[log D_ω(z_s, y_s)] + E[log(1 − D_ω(z_t, ŷ_t))]

By conditioning on labels the discriminator measures the *conditional*
H-divergence (same-label distribution gap) rather than the marginal one,
which is the quantity that directly bounds the target generalisation risk.

Architecture:
    (Z || label_embed)  →  Conv(64) → LReLU
                        →  Conv(32) → LReLU
                        →  AdaptiveAvgPool3D(1) → FC(1) → scalar probability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalDomainDiscriminator(nn.Module):
    """
    Args:
        freq_channels : channels of the input frequency feature Z  (= K)
        num_classes   : number of segmentation classes
        hidden         : hidden channel widths in the convolutional body
    """

    def __init__(
        self,
        freq_channels: int,
        num_classes: int,
        hidden: tuple = (64, 32),
        max_spatial_shape: tuple = (32, 32, 16),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.max_spatial_shape = max_spatial_shape

        # Lightweight label embedding: one-hot / soft label map → embed_dim
        label_embed_dim = 8
        self.label_embed = nn.Conv3d(num_classes, label_embed_dim,
                                     kernel_size=1, bias=False)

        in_channels = freq_channels + label_embed_dim

        layers = []
        for h in hidden:
            layers += [
                nn.Conv3d(in_channels, h, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(h),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            in_channels = h

        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Conv3d(in_channels, 1, kernel_size=1, bias=True)

        # Gradient reversal is applied *outside* this module during training
        # (see train.py) so that the encoder learns domain-invariant features.

    def forward(self, Z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Z     : (B, K, H, W, D)          — frequency features
            label : (B, num_classes, H, W, D) — one-hot / soft segmentation map

        Returns:
            logit : (B, 1)   — domain logit (≥0 → source/CT, <0 → target/MRI)
        """
        target_shape = tuple(min(dim, limit) for dim, limit in zip(Z.shape[2:], self.max_spatial_shape))
        if target_shape != Z.shape[2:]:
            Z = F.interpolate(Z, size=target_shape,
                              mode="trilinear", align_corners=False)

        if label.shape[2:] != Z.shape[2:]:
            label = F.interpolate(label.float(), size=Z.shape[2:],
                                  mode="trilinear", align_corners=False)

        label_feat = self.label_embed(label.float())   # (B, label_embed_dim, H, W, D)
        x = torch.cat([Z, label_feat], dim=1)          # (B, K+embed, H, W, D)
        x = self.body(x)
        x = self.head(x)
        x = self.pool(x).flatten(1)
        return x


# ─── Gradient Reversal Layer ──────────────────────────────────────────────────
# Used to implement the adversarial training for the encoder (flip gradient sign
# so the encoder *maximises* the discriminator loss, i.e., becomes domain-invariant).

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReversal(nn.Module):
    """Wraps GRL as a proper nn.Module with a tunable α scale."""

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.alpha)

    def set_alpha(self, alpha: float):
        self.alpha = alpha
