"""
Modal Adaptive Wavelet Transform (MAWT)
========================================
Implements a learnable 3-D multi-level wavelet decomposition.
At each level l the input is decomposed into:
  - W_low^l   : low-frequency approximation  (encodes global anatomy)
  - W_high_x^l: high-frequency detail along x (local texture / noise)
  - W_high_y^l: high-frequency detail along y
  - W_high_z^l: high-frequency detail along z

Filters are realised as depthwise (groups=C) strided Conv3d layers so that
the basis functions are learned from data, adapting to the very different
frequency distributions of CT and MRI.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAWTLayer(nn.Module):
    """Single-level 3-D learnable wavelet decomposition (stride-2)."""

    def __init__(self, in_channels: int):
        super().__init__()
        # Four depthwise 3-D convolutional filter banks (learnable wavelet bases)
        self.low_pass  = nn.Conv3d(in_channels, in_channels, kernel_size=3,
                                   stride=2, padding=1, groups=in_channels, bias=False)
        self.high_x    = nn.Conv3d(in_channels, in_channels, kernel_size=3,
                                   stride=2, padding=1, groups=in_channels, bias=False)
        self.high_y    = nn.Conv3d(in_channels, in_channels, kernel_size=3,
                                   stride=2, padding=1, groups=in_channels, bias=False)
        self.high_z    = nn.Conv3d(in_channels, in_channels, kernel_size=3,
                                   stride=2, padding=1, groups=in_channels, bias=False)

        # Initialise approximating to low-pass / high-pass behaviour
        self._init_weights()

    def _init_weights(self):
        # Low-pass: approximate average (all-ones / 27)
        nn.init.constant_(self.low_pass.weight, 1.0 / 27.0)
        # High-pass: approximate Laplacian-like (centre positive, surround negative)
        for m in [self.high_x, self.high_y, self.high_z]:
            nn.init.constant_(m.weight, -1.0 / 26.0)
            m.weight.data[:, :, 1, 1, 1] = 1.0

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W, D)
        Returns:
            W_low   : (B, C, H/2, W/2, D/2)
            W_high_x: (B, C, H/2, W/2, D/2)
            W_high_y: (B, C, H/2, W/2, D/2)
            W_high_z: (B, C, H/2, W/2, D/2)
        """
        return (
            self.low_pass(x),
            self.high_x(x),
            self.high_y(x),
            self.high_z(x),
        )


class MAWT(nn.Module):
    """
    Multi-level MAWT with L decomposition levels.

    Produces:
      - A list of low-frequency approximations: [W_low^1, ..., W_low^L]
      - A list of high-frequency detail tuples:  [(Wx, Wy, Wz)^1, ..., (Wx, Wy, Wz)^L]

    The final low-frequency coefficient W_low^L captures the coarsest global
    anatomy and is used as the anatomical prior inside Anatomic-FDA.
    """

    def __init__(self, in_channels: int, levels: int = 3):
        super().__init__()
        self.levels = levels
        # Each level processes the low-frequency output of the previous level;
        # the channel dimension stays constant across levels.
        self.layers = nn.ModuleList(
            [MAWTLayer(in_channels) for _ in range(levels)]
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W, D)  — input image (single channel) or feature map
        Returns:
            lows  : list of length L; lows[l] = W_low^{l+1}
            highs : list of length L; highs[l] = (W_high_x, W_high_y, W_high_z)^{l+1}
        """
        lows  = []
        highs = []
        current = x
        for layer in self.layers:
            w_low, w_hx, w_hy, w_hz = layer(current)
            lows.append(w_low)
            highs.append((w_hx, w_hy, w_hz))
            current = w_low  # cascade: next level input = current low-freq output
        return lows, highs
