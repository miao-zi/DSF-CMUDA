"""
DSF-CMGN — Dynamic Space-Frequency Cross-Modal Generalisation Network
======================================================================
End-to-end 3-D segmentation framework for CT → MRI cross-modal adaptation.

Forward pass (four logically progressive modules):

  [1] Modal-Adaptive Frequency Encoding
      x  ──MAWT──►  {W_low^l, W_high^l}_{l=1..L}   (multi-scale wavelet coefficients)
      x  ──FreqEncoder──► Z, A, P                    (unified subspace features + spectra)

  [2] Anatomic-FDA
      W_low^L, Z, A, P  ──► F_freq, M_A, M_P        (anatomy-attended freq features + masks)

  [3] ACG + Spatial Branch
      x  ──SpatialEncoder (DDCM)──► {F_spa^l}
      {F_spa^l}, F_freq, M_A, M_P  ──ACG──► {F_fused^l}

  [4] Decoder
      {F_fused^l}  ──Decoder──► logits               (pixel-wise segmentation)

All submodules are constructed eagerly in __init__ (K = freq_embed_channels // proj_ratio
is known at construction time via FrequencyEncoder.K).
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mawt             import MAWT
from .frequency_encoder import FrequencyEncoder
from .anatomic_fda      import AnatomicFDA
from .spatial_encoder   import SpatialEncoder
from .acg               import ACGFusion, Decoder
from .discriminator     import ConditionalDomainDiscriminator, GradientReversal


class DSFCMGN(nn.Module):
    """
    Args:
        in_channels         : number of image input channels  (1 for CT / MRI)
        num_classes         : number of segmentation output classes
        base_channels       : channel width at the first encoder level
        num_levels          : number of encoder/decoder levels  (= MAWT levels L)
        f_th                : NUFFT frequency threshold  (normalised, 0–0.5)
        density_ratio       : low-freq over-sampling factor k
        freq_embed_channels : internal freq embedding dim F  (paper notation)
        proj_ratio          : spectrum projection compression ratio  K = F // proj_ratio
        prior_channels      : hidden width inside Anatomic-FDA prior encoder
        max_dilation        : maximum dilation rate in DDCM  (1 … max_dilation)
        with_discriminator  : build domain discriminator (False during inference)
    """

    def __init__(
        self,
        in_channels:          int   = 1,
        num_classes:          int   = 3,
        base_channels:        int   = 32,
        num_levels:           int   = 3,
        f_th:                 float = 0.25,
        density_ratio:        float = 4.0,
        freq_embed_channels:  int   = 64,
        proj_ratio:           int   = 4,
        prior_channels:       int   = 32,
        max_dilation:         int   = 4,
        with_discriminator:   bool  = True,
    ):
        super().__init__()

        self.num_levels  = num_levels
        self.num_classes = num_classes

        # Channel widths at each encoder level: [base, base×2, base×4, ...]
        self.channel_list = [base_channels * (2 ** i) for i in range(num_levels)]

        # ── [1a] MAWT ─────────────────────────────────────────────────────────
        self.mawt = MAWT(in_channels=in_channels, levels=num_levels)

        # ── [1b] Frequency Encoder (NUFFT + embed + SpecProj) ─────────────────
        self.freq_encoder = FrequencyEncoder(
            f_th            = f_th,
            density_ratio   = density_ratio,
            embed_channels  = freq_embed_channels,
            proj_ratio      = proj_ratio,
        )
        K = self.freq_encoder.K   # unified subspace dim, known after construction

        # ── [2] Anatomic-FDA ───────────────────────────────────────────────────
        self.anatomic_fda = AnatomicFDA(
            wavelet_channels = in_channels,   # W_low^L has in_channels channels
            freq_channels    = K,
            prior_channels   = prior_channels,
            label_channels   = num_classes,
        )

        # ── [3a] Spatial Encoder (DDCM) ────────────────────────────────────────
        self.spatial_encoder = SpatialEncoder(
            in_channels  = in_channels,
            channel_list = self.channel_list,
            max_dilation = max_dilation,
        )

        # ── [3b] ACG Fusion ────────────────────────────────────────────────────
        self.acg = ACGFusion(
            channel_list  = self.channel_list,
            freq_channels = K,
        )

        # ── [4] Decoder ────────────────────────────────────────────────────────
        self.decoder = Decoder(
            channel_list = self.channel_list,
            num_classes  = num_classes,
        )

        # ── Domain Discriminator + GRL ─────────────────────────────────────────
        self.with_discriminator = with_discriminator
        self.grl  = GradientReversal(alpha=1.0)
        if with_discriminator:
            self.disc = ConditionalDomainDiscriminator(
                freq_channels = K,
                num_classes   = num_classes,
            )
        else:
            self.disc = None

    # ── Main forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        x:             torch.Tensor,
        label:         torch.Tensor | None = None,
        return_extras: bool                = False,
    ) -> dict:
        """
        Args:
            x     : (B, 1, H, W, D) — input CT or MRI volume
            label : (B, H, W, D)    — integer segmentation labels (training only)
            return_extras : return intermediate tensors for analysis / loss computation

        Returns:
            dict with keys:
              'logits'  : (B, num_classes, H, W, D)           — always present
              'Z'       : (B, K, H, W, D)                     — with return_extras
              'M_A','M_P': (B, K, H, W, D)                    — with return_extras
              'F_freq'  : (B, K, H, W, D)                     — with return_extras
              'F_fused' : list[Tensor]  (finest→coarsest)     — with return_extras
              'gates'   : list[Tensor]                         — with return_extras
        """
        # ── [1a] MAWT ─────────────────────────────────────────────────────────
        lows, _highs = self.mawt(x)     # lows[l] = W_low^{l+1}, each downsampled 2^l
        W_low_L = lows[-1]              # coarsest: (B, in_ch, H/2^L, W/2^L, D/2^L)

        # ── [1b] Frequency Encoder ────────────────────────────────────────────
        Z, A, P = self.freq_encoder(x)  # Z:(B,K,H,W,D)  A,P:(B,1,H,W,D)

        # ── [2] Anatomic-FDA ──────────────────────────────────────────────────
        label_onehot = None
        if label is not None:
            label_onehot = F.one_hot(label.long(), num_classes=self.num_classes)
            label_onehot = label_onehot.permute(0, 4, 1, 2, 3).float()

        F_freq, M_A, M_P = self.anatomic_fda(W_low_L, Z, label_onehot)

        # ── [3a] Spatial Encoder (DDCM) ───────────────────────────────────────
        spa_features = self.spatial_encoder(x)   # list len L: finest → coarsest

        # ── [3b] ACG Fusion ───────────────────────────────────────────────────
        fused_features, gates = self.acg(spa_features, F_freq, M_A, M_P)

        # ── [4] Decoder ───────────────────────────────────────────────────────
        logits = self.decoder(fused_features)    # (B, num_classes, H', W', D')

        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(logits, size=x.shape[2:],
                                   mode="trilinear", align_corners=False)

        out = {"logits": logits}
        if return_extras:
            out.update({
                "Z":       Z,
                "M_A":     M_A,
                "M_P":     M_P,
                "F_freq":  F_freq,
                "F_fused": fused_features,
                "gates":   gates,
            })
        return out

    # ── Discriminator forward ─────────────────────────────────────────────────

    def discriminate(
        self,
        Z:         torch.Tensor,
        label:     torch.Tensor,
        apply_grl: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            Z         : (B, K, H, W, D) — frequency features
            label     : (B, num_classes, H, W, D) — one-hot / soft label map
            apply_grl : flip gradients for encoder adversarial training

        Returns:
            logit : (B, 1)
        """
        if self.disc is None:
            raise RuntimeError("Build model with with_discriminator=True.")
        z_in = self.grl(Z) if apply_grl else Z
        return self.disc(z_in, label)

    # ── EMA helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def ema_update(ema_model: "DSFCMGN", model: "DSFCMGN", decay: float = 0.999):
        """In-place EMA update for pseudo-label generation on target domain."""
        with torch.no_grad():
            for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    @classmethod
    def build_ema(cls, model: "DSFCMGN") -> "DSFCMGN":
        """Deep-copy model and freeze all parameters (for EMA inference)."""
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
        return ema
