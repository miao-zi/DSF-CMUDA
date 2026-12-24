"""
Frequency Encoder
==================
Implements the two-stage frequency encoding pipeline described in the paper:

1. Non-Uniform FFT (NUFFT approximation)
   Medical images concentrate >90 % of their energy in low frequencies.
   Standard FFT samples uniformly → wastes capacity on high-frequency noise.
   We approximate NUFFT by applying a frequency-dependent density weighting
   mask to the standard 3-D FFT output:
       density(f) = k   if |f_norm| < f_th   (low-frequency, k=density_ratio)
                    1   otherwise             (high-frequency)
   The mask modulates the magnitude spectrum so that low-frequency bins carry
   proportionally higher effective resolution, preserving key anatomical detail
   while suppressing noise.
   An additional anatomical prior filter kernel (built from population-level
   CT/MRI frequency statistics, approximated here as a Gaussian low-pass) is
   applied to the NUFFT output to retain semantically meaningful spectral
   components.

2. Learnable Spectrum Projection
   A shared learnable projection matrix P_φ ∈ R^{K × F} maps the
   heterogeneous CT / MRI frequency features to a unified anatomical subspace
   of dimension K = F / proj_ratio.  Sharing P_φ across modalities is the
   core mechanism for minimising the conditional H-divergence.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── helpers ──────────────────────────────────────────────────────────────────

def _freq_norm_grid(shape: tuple, device: torch.device) -> torch.Tensor:
    """
    Returns a tensor of normalised frequency magnitudes |f| ∈ [0, 0.5√3]
    matching the given spatial shape (D, H, W).
    """
    D, H, W = shape
    fd = torch.fft.fftfreq(D, device=device)   # values in (-0.5, 0.5]
    fh = torch.fft.fftfreq(H, device=device)
    fw = torch.fft.fftfreq(W, device=device)
    gd, gh, gw = torch.meshgrid(fd, fh, fw, indexing="ij")
    return torch.sqrt(gd ** 2 + gh ** 2 + gw ** 2)   # (D, H, W)


def build_nufft_density_mask(
    shape: tuple,
    f_th: float = 0.25,
    density_ratio: float = 4.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Frequency-dependent sampling density mask W(f).
    Shape: (1, 1, D, H, W) for broadcasting with a batch of feature maps.
    """
    freq_mag = _freq_norm_grid(shape, device)          # (D, H, W)
    mask = torch.where(freq_mag < f_th,
                       torch.full_like(freq_mag, density_ratio),
                       torch.ones_like(freq_mag))
    return mask.unsqueeze(0).unsqueeze(0)              # (1, 1, D, H, W)


def build_anatomical_prior_filter(
    shape: tuple,
    sigma: float = 0.15,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Gaussian low-pass kernel in the frequency domain that emphasises the
    anatomically relevant frequency band (approximation of a population-level
    CT/MRI spectral prior).  σ is expressed as a fraction of Nyquist.
    Shape: (1, 1, D, H, W).
    """
    freq_mag = _freq_norm_grid(shape, device)
    kernel = torch.exp(-(freq_mag ** 2) / (2 * sigma ** 2))
    return kernel.unsqueeze(0).unsqueeze(0)            # (1, 1, D, H, W)


# ─── NUFFT approximation layer ────────────────────────────────────────────────

class NUFFTEncoder(nn.Module):
    """
    Approximated 3-D NUFFT encoder for a volumetric image.

    Input : x  ∈ R^{B × 1 × H × W × D}  (single-modality 3-D volume)
    Output: amplitude A and phase P tensors in the re-weighted frequency domain,
            both of shape (B, 1, H, W, D).

    The density mask and anatomical prior filter are pre-computed and cached on
    first use (or when the spatial size changes).
    """

    def __init__(self, f_th: float = 0.25, density_ratio: float = 4.0,
                 prior_sigma: float = 0.15):
        super().__init__()
        self.f_th          = f_th
        self.density_ratio = density_ratio
        self.prior_sigma   = prior_sigma

        self._cached_shape  = None
        self._density_mask  = None
        self._prior_filter  = None

    def _build_masks(self, shape: tuple, device: torch.device):
        if shape != self._cached_shape:
            self._density_mask = build_nufft_density_mask(
                shape, self.f_th, self.density_ratio, device)
            self._prior_filter = build_anatomical_prior_filter(
                shape, self.prior_sigma, device)
            self._cached_shape = shape

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 1, H, W, D)
        Returns:
            A: amplitude  (B, 1, H, W, D)  – re-weighted and prior-filtered
            P: phase      (B, 1, H, W, D)
        """
        spatial_shape = x.shape[2:]          # (H, W, D)
        self._build_masks(spatial_shape, x.device)

        with torch.cuda.amp.autocast(enabled=False):
            X_freq = torch.fft.fftn(x.float(), dim=(-3, -2, -1), norm="ortho")
            A = X_freq.abs()
            P = X_freq.angle()
            A = A * self._density_mask.to(device=x.device, dtype=A.dtype)
            A = A * self._prior_filter.to(device=x.device, dtype=A.dtype)
            A = torch.log1p(A)

        return A, P

    def inverse(self, A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """Reconstruct spatial features from weighted amplitude + phase."""
        with torch.cuda.amp.autocast(enabled=False):
            X_freq = torch.expm1(A.float()) * torch.exp(1j * P.float())
            return torch.fft.ifftn(X_freq, dim=(-3, -2, -1), norm="ortho").real


# ─── Learnable spectrum projection ────────────────────────────────────────────

class SpectrumProjection(nn.Module):
    """
    Learnable spectrum projection P_φ ∈ R^{K × F}.

    Projects the flattened frequency feature vector of each spatial position
    from dimension F (original frequency channels) to K = F // proj_ratio
    (unified anatomical subspace).

    Implemented as a 1-D convolution over the channel axis (equiv. to a shared
    linear map across all spatial positions) to keep the operation fully
    differentiable and GPU-efficient.

    Input : Z_raw ∈ R^{B × F × H × W × D}
    Output: Z     ∈ R^{B × K × H × W × D}

    Both CT and MRI features are projected with the *same* P_φ,
    forcing the network to map heterogeneous modal features into a shared
    anatomy-aligned subspace.
    """

    def __init__(self, in_dim: int, proj_ratio: int = 4):
        super().__init__()
        self.K = max(1, in_dim // proj_ratio)
        self.proj = nn.Conv3d(in_dim, self.K, kernel_size=1, bias=False)
        nn.init.orthogonal_(self.proj.weight.view(self.K, -1))

    def forward(self, Z_raw: torch.Tensor) -> torch.Tensor:
        return self.proj(Z_raw)


# ─── Full frequency encoder (NUFFT → embed → projection) ─────────────────────

class FrequencyEncoder(nn.Module):
    """
    Combines NUFFTEncoder + a 1×1×1 frequency embedding conv + SpectrumProjection.

    Pipeline:
        x  ──NUFFT──►  A (amplitude), P (phase)     both (B, 1, H, W, D)
        [A, P]  ──embed_conv──►  freq_embed         (B, F, H, W, D)
        freq_embed  ──SpecProj──►  Z                (B, K, H, W, D)

    where F = embed_channels (default 64) and K = F // proj_ratio (default 16).
    K is known at construction time, so all downstream modules can be built
    non-lazily.

    Attributes:
        K : int   — output channel dimension (unified anatomical subspace dim)
    """

    def __init__(
        self,
        f_th:            float = 0.25,
        density_ratio:   float = 4.0,
        embed_channels:  int   = 64,
        proj_ratio:      int   = 4,
        prior_sigma:     float = 0.15,
    ):
        super().__init__()
        self.nufft = NUFFTEncoder(
            f_th=f_th, density_ratio=density_ratio, prior_sigma=prior_sigma
        )

        # 1×1×1 conv: [amplitude ‖ phase] (2 ch) → embed_channels
        self.embed_conv = nn.Conv3d(2, embed_channels, kernel_size=1, bias=False)

        # Learnable spectrum projection  P_φ : embed_channels → K
        self.proj = SpectrumProjection(embed_channels, proj_ratio)

        # K is a fixed, known constant after construction
        self.K = self.proj.K

    def forward(self, x: torch.Tensor):
        """
        Args:
            x : (B, C, H, W, D)  — raw input volume (C == 1 for single-modality)
        Returns:
            Z : (B, K, H, W, D)  — features in unified anatomical subspace
            A : (B, 1, H, W, D)  — density-weighted amplitude spectrum
            P : (B, 1, H, W, D)  — phase spectrum
        """
        with torch.cuda.amp.autocast(enabled=False):
            A, P = self.nufft(x)
            freq_feat = torch.cat([A, P / math.pi], dim=1)
            freq_embed = self.embed_conv(freq_feat.float())
            Z = self.proj(freq_embed)
        return Z, A, P
