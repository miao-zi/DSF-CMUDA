"""
Anatomic Consistency Gating (ACG) — Space-Frequency Collaborative Tuning
=========================================================================
ACG fuses the multi-scale spatial features F_spa (from DDCM) and the
frequency features F_freq (from Anatomic-FDA) at each scale l,
guided by the anatomical attention weights M_A and M_P produced by Anatomic-FDA.

Step 1 — Global anatomical attention weight
    M_anat = AvgPool3D( Resize3D(M_A + M_P) )
    → channel-level scalar that encodes how "anatomy-rich" each feature channel is.

Step 2 — Scale-wise gated fusion
    g^l  = σ( Conv3D_{1×1×1}( M_anat^l ⊙ F_spa^l  +  F_freq^l ) )
    F_fused^l = g^l ⊙ F_spa^l  +  (1 − g^l) ⊙ F_freq^l

Semantic interpretation:
  · Anatomically clear regions (organ boundary, lesion edge):
        g^l small  → frequency global-structure features dominate
        → preserves morphological accuracy
  · Texture-rich / fine-lesion regions:
        g^l large  → spatial detail features dominate
        → preserves boundary precision

The fused features F_fused are passed as skip connections to the 3D U-Net
decoder to produce the final segmentation mask.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ACGScale(nn.Module):
    """
    ACG fusion at a single encoder scale.

    Args:
        spa_channels  : channels of F_spa^l
        freq_channels : channels of F_freq^l  (may differ; 1×1 conv adapts)
    """

    def __init__(self, spa_channels: int, freq_channels: int):
        super().__init__()
        # Align frequency feature channels to spatial feature channels if needed
        self.freq_adapt = (
            nn.Conv3d(freq_channels, spa_channels, kernel_size=1, bias=False)
            if freq_channels != spa_channels else nn.Identity()
        )

        # Gate computation: 1×1×1 Conv → Sigmoid
        self.gate_conv = nn.Conv3d(spa_channels, spa_channels,
                                   kernel_size=1, bias=True)

    def forward(
        self,
        F_spa_l: torch.Tensor,
        F_freq_l: torch.Tensor,
        M_anat_l: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            F_spa_l  : (B, C_spa, H, W, D)
            F_freq_l : (B, C_freq, H, W, D)
            M_anat_l : (B, C_spa, 1, 1, 1)  — channel-level global anatomical weight

        Returns:
            F_fused  : (B, C_spa, H, W, D)
            g        : (B, C_spa, H, W, D)  — gate weights (for logging / analysis)
        """
        # Align freq channels
        F_freq_l = self.freq_adapt(F_freq_l)   # → (B, C_spa, H, W, D)

        # Align spatial resolutions (F_freq may come from iFFT at full input res)
        if F_freq_l.shape[2:] != F_spa_l.shape[2:]:
            F_freq_l = F.interpolate(F_freq_l, size=F_spa_l.shape[2:],
                                     mode="trilinear", align_corners=False)

        # Gate: g^l = σ( Conv( M_anat^l ⊙ F_spa^l + F_freq^l ) )
        g = torch.sigmoid(self.gate_conv(M_anat_l * F_spa_l + F_freq_l))

        # Gated fusion
        F_fused = g * F_spa_l + (1.0 - g) * F_freq_l
        return F_fused, g


class ACGFusion(nn.Module):
    """
    Multi-scale ACG fusion module.

    Applies ACGScale at each of the L encoder levels and returns the list of
    fused feature maps that feed the skip connections of the decoder.

    Args:
        channel_list  : [C_0, C_1, ..., C_{L-1}]  — spatial encoder channel widths
        freq_channels : channel width of Anatomic-FDA output (F_freq)
    """

    def __init__(self, channel_list: list, freq_channels: int):
        super().__init__()
        self.scales = nn.ModuleList([
            ACGScale(c, freq_channels) for c in channel_list
        ])

    @staticmethod
    def _build_manat(M_A: torch.Tensor, M_P: torch.Tensor,
                     target_spa_channels: int) -> torch.Tensor:
        """
        M_anat = AvgPool3D( Resize3D(M_A + M_P) )  → (B, C_spa, 1, 1, 1)

        Channel dimension of M_anat is broadcast-matched to spa_channels via
        adaptive average pooling over channels.
        """
        # Combine amplitude and phase masks
        M_sum = M_A + M_P                              # (B, K, H_f, W_f, D_f)

        # Global spatial pooling → channel-level weights
        M_pool = F.adaptive_avg_pool3d(M_sum, 1)       # (B, K, 1, 1, 1)

        # Adapt channel dimension to match spatial feature channels
        # (K → C_spa via 1-D adaptive avg pool along channel axis)
        if M_pool.shape[1] != target_spa_channels:
            bsz = M_pool.shape[0]
            channel_vec = M_pool.view(bsz, 1, M_pool.shape[1])
            channel_vec = F.adaptive_avg_pool1d(channel_vec, target_spa_channels)
            M_pool = channel_vec.view(bsz, target_spa_channels, 1, 1, 1)

        return M_pool   # (B, C_spa, 1, 1, 1)

    def forward(
        self,
        spa_features: list,
        freq_feature: torch.Tensor,
        M_A: torch.Tensor,
        M_P: torch.Tensor,
    ) -> tuple[list, list]:
        """
        Args:
            spa_features : [F_spa^1, ..., F_spa^L]  from SpatialEncoder
            freq_feature : F_freq from Anatomic-FDA  (B, K, H_f, W_f, D_f)
            M_A          : amplitude attention mask   (B, K, H_f, W_f, D_f)
            M_P          : phase     attention mask   (B, K, H_f, W_f, D_f)

        Returns:
            fused_features : [F_fused^1, ..., F_fused^L]
            gates          : [g^1, ..., g^L]  (for analysis / visualisation)
        """
        fused_features = []
        gates          = []

        for l, (scale_module, F_spa_l) in enumerate(zip(self.scales, spa_features)):
            C_spa = F_spa_l.shape[1]
            M_anat_l = self._build_manat(M_A, M_P, C_spa)   # (B, C_spa, 1, 1, 1)

            # Resize frequency feature to this scale's spatial resolution
            F_freq_l = F.interpolate(freq_feature, size=F_spa_l.shape[2:],
                                     mode="trilinear", align_corners=False)

            F_fused_l, g_l = scale_module(F_spa_l, F_freq_l, M_anat_l)
            fused_features.append(F_fused_l)
            gates.append(g_l)

        return fused_features, gates


# ─── 3D U-Net Decoder ─────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    One U-Net decoder step: bilinear upsample → concatenate skip → 2× Conv+IN+ReLU.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels + skip_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class Decoder(nn.Module):
    """
    3D U-Net decoder with skip connections from ACG-fused features.

    channel_list : encoder channel widths [C_0, C_1, ..., C_{L-1}] in
                   *ascending* order (coarsest = C_{L-1}).
    num_classes  : number of segmentation output classes.
    """

    def __init__(self, channel_list: list, num_classes: int):
        super().__init__()
        rev = list(reversed(channel_list))   # coarsest first: [C_{L-1}, ..., C_0]

        self.blocks = nn.ModuleList()
        for i in range(len(rev) - 1):
            in_c   = rev[i]
            skip_c = rev[i + 1]
            out_c  = rev[i + 1]
            self.blocks.append(DecoderBlock(in_c, skip_c, out_c))

        # Final 1×1 conv → class logits
        self.head = nn.Conv3d(rev[-1], num_classes, kernel_size=1)

    def forward(self, fused_features: list) -> torch.Tensor:
        """
        Args:
            fused_features: [F_fused^1, ..., F_fused^L]  (finest → coarsest)
        Returns:
            logits: (B, num_classes, H, W, D)  at input resolution
        """
        # Start from coarsest feature
        skips = list(reversed(fused_features))   # index 0 = coarsest
        x = skips[0]
        for i, block in enumerate(self.blocks):
            x = block(x, skips[i + 1])

        return self.head(x)
