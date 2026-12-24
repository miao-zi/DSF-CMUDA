"""
Spatial Encoder with Dynamic Dilated Convolution Module (DDCM)
===============================================================
The spatial branch mirrors a standard 3D U-Net encoder but replaces the fixed
3×3×3 convolutions with DDCM layers.

DDCM — Dynamic Dilated Convolution Module
------------------------------------------
Medical lesions span a huge size range (brain tumours: mm → cm).  A fixed
receptive field cannot adapt to this variability.

At encoder level l the dilation rate d(l) is predicted on-the-fly:
    d(l) = round(1 + 3 · σ(MLP(GAP(F_spa^{l-1}))))   ∈ {1, 2, 3, 4}

We implement this as a soft weighted sum over four parallel dilated convs
(differentiable and GPU-friendly):
    F_out = Σ_{d=1}^{4}  w_d · Conv_{3×3×3, dilation=d}(F_in)
    where w = softmax(MLP(GAP(F_in)))   ∈ R^4

Each encoder stage consists of:
  DDCMBlock → InstanceNorm → ReLU → DDCMBlock → InstanceNorm → ReLU
followed by a strided 2×2×2 max-pool for downsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDCMBlock(nn.Module):
    """
    One Dynamic Dilated Convolutional block.

    Four parallel Conv3D layers (dilation 1–4) are summed with soft weights
    predicted by a lightweight MLP from the global average pooled input.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 max_dilation: int = 4):
        super().__init__()
        self.max_dilation = max_dilation

        # Parallel dilated convolutions (same padding to preserve spatial size)
        self.dilated_convs = nn.ModuleList([
            nn.Conv3d(in_channels, out_channels,
                      kernel_size=3, dilation=d, padding=d, bias=False)
            for d in range(1, max_dilation + 1)
        ])

        # Lightweight MLP: GAP(F) → weight vector w ∈ R^{max_dilation}
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.rate_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, max(in_channels // 4, max_dilation)),
            nn.ReLU(inplace=True),
            nn.Linear(max(in_channels // 4, max_dilation), max_dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W, D)
        Returns:
            out: (B, C_out, H, W, D)  — dynamically dilation-weighted output
        """
        # Predict soft dilation weights from global context
        w = self.rate_mlp(self.gap(x))        # (B, max_dilation)
        w = F.softmax(w, dim=1)               # (B, max_dilation)

        # Apply each dilated conv and accumulate weighted sum
        out = None
        for i, conv in enumerate(self.dilated_convs):
            feat = conv(x)                    # (B, C_out, H, W, D)
            weight_i = w[:, i].view(-1, 1, 1, 1, 1)
            out = feat * weight_i if out is None else out + feat * weight_i

        return out


class DDCMStage(nn.Module):
    """
    One encoder stage: two DDCM blocks wrapped with InstanceNorm + ReLU.
    Downsampling is NOT included here — handled by the SpatialEncoder via MaxPool.
    """

    def __init__(self, in_channels: int, out_channels: int, max_dilation: int = 4):
        super().__init__()
        self.block1 = nn.Sequential(
            DDCMBlock(in_channels, out_channels, max_dilation),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            DDCMBlock(out_channels, out_channels, max_dilation),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(x))


class SpatialEncoder(nn.Module):
    """
    Multi-scale 3D spatial encoder built from DDCM stages.

    Produces L feature maps at progressively halved spatial resolutions:
        F_spa = [F_spa^1, F_spa^2, ..., F_spa^L]

    These are spatially aligned with the MAWT wavelet coefficients and the
    Anatomic-FDA frequency features so that ACG can fuse them scale-by-scale.

    Args:
        in_channels   : number of input image channels (typically 1)
        channel_list  : list of channel widths at each level, e.g. [32, 64, 128]
        max_dilation  : maximum dilation rate for DDCM (1 to max_dilation)
    """

    def __init__(self, in_channels: int, channel_list: list, max_dilation: int = 4):
        super().__init__()
        self.num_levels = len(channel_list)

        # Initial projection: in_channels → channel_list[0]
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, channel_list[0],
                      kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channel_list[0]),
            nn.ReLU(inplace=True),
        )

        self.stages = nn.ModuleList()
        self.pools  = nn.ModuleList()

        for i in range(self.num_levels):
            c_in  = channel_list[i]
            c_out = channel_list[i]
            self.stages.append(DDCMStage(c_in, c_out, max_dilation))
            if i < self.num_levels - 1:
                # Strided max-pool for downsampling + channel expansion
                c_next = channel_list[i + 1]
                self.pools.append(nn.Sequential(
                    nn.MaxPool3d(kernel_size=2, stride=2),
                    nn.Conv3d(c_out, c_next, kernel_size=1, bias=False),
                ))
            else:
                self.pools.append(nn.Identity())

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C_in, H, W, D)
        Returns:
            features: list of length num_levels
                      features[l] = F_spa^{l+1} at resolution H/(2^l)
        """
        features = []
        feat = self.stem(x)
        for i, (stage, pool) in enumerate(zip(self.stages, self.pools)):
            feat = stage(feat)
            features.append(feat)
            if i < self.num_levels - 1:
                feat = pool(feat)
        return features
