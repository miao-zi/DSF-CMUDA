import os


class Config:
    # ── Experiment protocol ───────────────────────────────────────────────────
    # "atlas_lits" : same-organ 3-class UDA, ATLAS liver T1 MRI -> LiTS CT
    # "crc_lits"   : legacy cross-organ pairing (kept for reference)
    protocol          = "atlas_lits"
    atlas_root        = r"/media/ext_disk/miaoyu/atlas-train-dataset-1.0.1/train"
    lits_root         = r"/media/ext_disk/miaoyu/LITS17"
    splits_dir        = r"/home/miaoyu/MY/CT-MRI/splits"
    atlas_split_json  = "atlas_48_12.json"
    lits_split_json   = "lits_105_26.json"
    manifest_atlas    = r"/home/miaoyu/MY/CT-MRI/manifest_train.csv"
    manifest_lits     = r"/home/miaoyu/MY/CT-MRI/manifest_lits.csv"
    # Unified physical spacing (image: linear, label: nearest neighbour)
    target_spacing    = (1.0, 1.0, 2.0)     # (x, y, z) mm
    # Resampled volumes are cached on disk to keep the training loop compute-bound
    preproc_cache_dir = r"/media/ext_disk/miaoyu/_cache/atlas_lits_preproc"

    # ── Data ──────────────────────────────────────────────────────────────────
    data_root         = "data"
    #ct_data_root      = r"E:\LiTS\LITS17"
    ct_data_root      = r"/media/ext_disk/miaoyu/LITS17"            # target domain (CT)
    # Source domain (ATLAS MRI training set: <root>/train/imagesTr + labelsTr)
    atlas_data_root   = r"/media/ext_disk/miaoyu/atlas-train-dataset-1.0.1"
    #mri_data_root     = r"E:\data"
    mri_data_root     = r"/media/ext_disk/miaoyu/data"              # legacy MRI root (unused as source)
    mri_dcm_subdir    = "dcm"
    mri_nii_subdir    = "nii"
    #ct_zip_cache_dir  = r"E:\LiTS\LITS17\_cache"
    ct_zip_cache_dir  = r"/media/ext_disk/miaoyu/_cache"
    ct_val_ratio      = 0.1
    ct_test_ratio     = 0.1
    atlas_val_ratio   = 0.1
    atlas_test_ratio  = 0.1
    mri_val_ratio     = 0.1       # legacy MRI splits
    mri_test_ratio    = 0.1
    ct_hu_min         = -200.0
    ct_hu_max         = 250.0
    # ATLAS MRI intensities have no absolute scale and differ across scans, so the
    # source domain uses per-case percentile clipping instead of a fixed HU window.
    #   "hu"     -> fixed [ct_hu_min, ct_hu_max] window (LiTS / target domain)
    #   "robust" -> per-case percentile clipping (ATLAS MRI / source domain)
    atlas_norm_mode        = "robust"
    atlas_norm_percentiles = (1.0, 99.0)
    # MRI normalisation for the atlas_lits protocol: percentile clip + z-score,
    # both estimated on non-zero voxels only (never a fixed HU window).
    mri_clip_percentiles  = (1.0, 99.0)
    mri_zscore            = True
    num_classes       = 3          # LiTS: background / liver / tumor
    in_channels       = 1          # single-modality input (CT or MRI)
    patch_size        = (128, 128, 64)   # (H, W, D) of training patches
    tumor_center_prob = 0.5        # P(patch centred on a tumour voxel) during source training

    # ── Model ─────────────────────────────────────────────────────────────────
    base_channels  = 32         # channel width at the first encoder level
    num_levels     = 3          # encoder/decoder depth (= MAWT levels L)
    mawt_levels    = 3          # wavelet decomposition levels (must == num_levels)

    # Frequency encoder
    f_th              = 0.25   # normalised frequency threshold separating low/high
    density_ratio     = 4      # k: low-freq sampling density relative to high-freq
    freq_embed_channels = 64   # channels after initial freq embedding (F in the paper)
    proj_ratio        = 4      # K = freq_embed_channels / proj_ratio (unified subspace)
    # K (unified subspace dim) = freq_embed_channels // proj_ratio = 16

    # ── Augmentation ──────────────────────────────────────────────────────────
    cfmix_alpha    = 0.5        # Beta(α, α) parameter for amplitude interpolation
    cfmix_prob     = 0.5        # probability of applying Med-CFMix per batch

    # ── Loss weights ──────────────────────────────────────────────────────────
    lambda_adv     = 0.1
    lambda_consist = 0.05

    # ── Optimiser ─────────────────────────────────────────────────────────────
    lr             = 1e-4
    weight_decay   = 1e-5
    batch_size     = 8          # paper protocol: 8 x 2 accumulation = 16 effective
    grad_accum_steps = 2
    num_epochs     = 90
    warmup_epochs  = 5
    use_amp        = True
    seeds          = (42, 43, 44)   # main table: mean ± SD over 3 seeds

    # ── EMA (for pseudo-label generation in adversarial training) ─────────────
    ema_decay      = 0.999

    # ── Logging / Checkpoints ─────────────────────────────────────────────────
    log_dir        = "logs"
    ckpt_dir       = "checkpoints"
    save_every     = 10         # save checkpoint every N epochs
    val_every      = 1          # validate every epoch (model selection on source val)

    # ── Device ────────────────────────────────────────────────────────────────
    device         = "cuda"
    num_workers    = 0
    num_threads    = 20         # CPU intra-op threads (caps per-thread workspace memory)
    seed           = 42

    # Derived properties (computed at runtime)
    @classmethod
    def channel_list(cls):
        """Returns channel sizes at each encoder level."""
        return [cls.base_channels * (2 ** i) for i in range(cls.num_levels)]

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.log_dir,  exist_ok=True)
        os.makedirs(cls.ckpt_dir, exist_ok=True)
