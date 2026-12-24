from __future__ import annotations

import os
import re
import json
import zipfile
import random
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
from nibabel.dataobj_images import DataobjImage
import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset


def _is_nifti_file(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz") or name.endswith(".nii.zip")


def _numeric_stem_id(name: str) -> int | None:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else None


def _ensure_extracted(zip_path: Path, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith((".nii", ".nii.gz"))]
        if not members:
            raise FileNotFoundError(f"No NIfTI file found in zip: {zip_path}")
        member = members[0]
        member_info = zf.getinfo(member)
        target_path = cache_dir / Path(member).name
        needs_extract = True
        if target_path.exists() and target_path.stat().st_size == member_info.file_size:
            needs_extract = False
        elif target_path.exists():
            target_path.unlink()
        if needs_extract:
            zf.extract(member, path=cache_dir)
            extracted_path = cache_dir / member
            if extracted_path != target_path:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists():
                    target_path.unlink()
                extracted_path.replace(target_path)
                parent_dir = extracted_path.parent
                while parent_dir != cache_dir and parent_dir.exists() and not any(parent_dir.iterdir()):
                    parent_dir.rmdir()
                    parent_dir = parent_dir.parent
        return target_path


def _resolve_nifti_path(path: Path, cache_dir: Path | None = None) -> Path:
    if path.suffix.lower() == ".zip":
        if cache_dir is None:
            raise ValueError(f"cache_dir is required for zipped file: {path}")
        return _ensure_extracted(path, cache_dir)
    return path


def _read_nifti_volume(real_path: Path) -> np.ndarray:
    """Load a NIfTI volume, narrowing nibabel's return type to DataobjImage.

    ``nib.load`` is typed as returning ``FileBasedImage``, while ``get_fdata`` is
    declared on ``DataobjImage``; the isinstance check restores the correct type.
    """
    image = nib.load(str(real_path))
    if not isinstance(image, DataobjImage):
        raise TypeError(
            f"Unsupported NIfTI image type for {real_path}: {type(image).__name__}"
        )
    return np.asarray(image.get_fdata(), dtype=np.float32)


def _load_nifti(path: Path, cache_dir: Path | None = None) -> np.ndarray:
    real_path = _resolve_nifti_path(path, cache_dir=cache_dir)
    try:
        array = _read_nifti_volume(real_path)
    except OSError:
        if path.suffix.lower() != ".zip" or cache_dir is None:
            raise
        if real_path.exists():
            real_path.unlink()
        real_path = _resolve_nifti_path(path, cache_dir=cache_dir)
        array = _read_nifti_volume(real_path)
    return np.asarray(array, dtype=np.float32)


def _load_dicom_series(series_dir: Path) -> np.ndarray:
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(series_dir))
    if series_ids:
        dicom_files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series_dir), series_ids[0])
    else:
        dicom_files = sorted([str(p) for p in series_dir.iterdir() if p.is_file()])
    if not dicom_files:
        raise FileNotFoundError(f"No DICOM files found in: {series_dir}")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(dicom_files)
    image = reader.Execute()
    array = sitk.GetArrayFromImage(image)
    array = np.transpose(array, (2, 1, 0))
    return np.asarray(array, dtype=np.float32)


def _strip_medical_suffix(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        name = name[:-7]
    elif lower.endswith(".nii.zip"):
        name = name[:-8]
    elif lower.endswith(".nii"):
        name = name[:-4]
    elif lower.endswith(".zip"):
        name = name[:-4]
    if name.endswith("_Merge"):
        name = name[:-6]
    return name


def _clip_and_normalize_ct(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / max(hu_max - hu_min, 1e-6)
    return volume.astype(np.float32)


def _normalize_robust(volume: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    """Per-case percentile clipping for volumes with non-harmonised intensities.

    MRI (and some raw CT exports) have no absolute intensity scale, so a fixed
    window would saturate different tissues in each volume; clipping to the
    per-case [low_pct, high_pct] range keeps soft-tissue contrast comparable.
    """
    reference = volume[volume != 0]
    if reference.size == 0:
        reference = volume
    lo, hi = np.percentile(reference, [low_pct, high_pct])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    volume = np.clip(volume, lo, hi)
    return ((volume - lo) / (hi - lo)).astype(np.float32)


def _detect_ct_layout(root: Path) -> Tuple[Path, Path, str]:
    """Locate image/label folders for a CT dataset root.

    Returns (images_dir, labels_dir, layout) where layout is one of:
      - "msd"  : <root>/train/imagesTr + <root>/train/labelsTr (ATLAS, MSD style)
                 or <root>/imagesTr + <root>/labelsTr
      - "lits" : flat <root>/volume-*/segmentation-* files (LiTS17)
    """
    for candidate in (root / "train", root):
        images_dir = candidate / "imagesTr"
        labels_dir = candidate / "labelsTr"
        if images_dir.is_dir() and labels_dir.is_dir():
            return images_dir, labels_dir, "msd"
    return root, root, "lits"


def _normalize_mri(volume: np.ndarray) -> np.ndarray:
    mask = volume != 0
    if mask.any():
        values = volume[mask]
        mean = values.mean()
        std = values.std()
        volume = (volume - mean) / max(std, 1e-6)
    else:
        mean = volume.mean()
        std = volume.std()
        volume = (volume - mean) / max(std, 1e-6)
    return volume.astype(np.float32)


def _normalize_mri_zscore(
    volume: np.ndarray,
    percentiles: Tuple[float, float] = (1.0, 99.0),
) -> np.ndarray:
    """MRI normalisation used by the atlas_lits protocol.

    Percentile clipping and the z-score statistics are both estimated on
    non-zero voxels (MRI background/air is exactly 0 after canonical loading),
    because ATLAS intensities are magnitude images without an absolute scale.
    """
    volume = np.asarray(volume, dtype=np.float32)
    mask = volume != 0
    reference = volume[mask] if mask.any() else volume.ravel()
    lo, hi = np.percentile(reference, [percentiles[0], percentiles[1]])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    clipped = np.clip(volume, lo, hi)
    stats = clipped[mask] if mask.any() else clipped.ravel()
    mean = float(stats.mean())
    std = float(stats.std())
    return ((clipped - mean) / max(std, 1e-6)).astype(np.float32)


# ─── Physical-spacing resampling + on-disk cache (atlas_lits protocol) ───────

def _read_nifti_spacing(path: Path, cache_dir: Path | None = None) -> Tuple[float, float, float]:
    real_path = _resolve_nifti_path(path, cache_dir=cache_dir)
    header = nib.load(str(real_path)).header
    zooms = header.get_zooms()[:3]
    return tuple(float(z) for z in zooms)


def _reference_grid(reference_path: Path, cache_dir: Path | None = None) -> Tuple[Tuple[int, ...], Tuple[float, float, float]]:
    """Native shape and spacing of the *image* a label lives on.

    Several LiTS segmentation files carry a wrong header spacing (e.g. ``1x1x1``
    for a ``0.902x0.902x3.0`` volume), so labels must always be resampled with
    the image geometry instead of their own header.
    """
    real_path = _resolve_nifti_path(reference_path, cache_dir=cache_dir)
    image = nib.load(str(real_path))
    return tuple(image.shape), tuple(float(z) for z in image.header.get_zooms()[:3])


def _resample_to_spacing(
    volume: np.ndarray,
    source_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    is_label: bool = False,
) -> np.ndarray:
    """Resample an ``(X, Y, Z)`` volume to ``target_spacing`` millimetres.

    Images use linear interpolation, labels use nearest neighbour. SimpleITK
    stores volumes as ``(Z, Y, X)`` while nibabel uses ``(X, Y, Z)``, so the
    array is transposed before and after resampling; the nibabel axis order is
    preserved and spacing is applied to the matching physical axis.
    """
    source_spacing = tuple(float(s) for s in source_spacing)
    target_spacing = tuple(float(t) for t in target_spacing)
    if np.allclose(source_spacing, target_spacing):
        return volume

    if is_label:
        data = np.asarray(volume).astype(np.uint8)
    else:
        data = np.asarray(volume, dtype=np.float32)

    src = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    src.SetSpacing(source_spacing)

    out_size = [
        max(int(round(dim * s / t)), 1)
        for dim, s, t in zip(data.shape, source_spacing, target_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(out_size)
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetOutputOrigin(src.GetOrigin())
    resampler.SetOutputDirection(src.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    )
    resampler.SetDefaultPixelValue(0)
    out = sitk.GetArrayFromImage(resampler.Execute(src))
    return np.transpose(out, (2, 1, 0))


def _cached_array(cache_path: Path, builder) -> np.ndarray:
    """Load ``cache_path`` or build it once and persist it (atomic write)."""
    if cache_path.exists():
        return np.load(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    array = builder()
    tmp_path = cache_path.with_name(cache_path.name + ".tmp.npy")
    np.save(tmp_path, array)
    os.replace(tmp_path, cache_path)
    return array


def _fit_and_crop_tumor_aware(
    image: np.ndarray,
    label: np.ndarray | None,
    patch_size: Tuple[int, int, int],
    train: bool,
    tumor_prob: float = 0.5,
    tumor_class: int = 2,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Crop a patch, optionally centred on a tumour voxel.

    ATLAS tumours can be as small as ~800 voxels, so uniform random cropping
    discards the foreground in most patches. With probability ``tumor_prob`` the
    patch is placed so that a randomly chosen tumour voxel is inside it.
    """
    image = _pad_to_shape(image, patch_size, value=0)
    if label is not None:
        label = _pad_to_shape(label, patch_size, value=0)

    start = None
    if train and label is not None and tumor_prob > 0 and random.random() < tumor_prob:
        coords = np.argwhere(label == tumor_class)
        if coords.size:
            voxel = coords[random.randrange(coords.shape[0])]
            start = tuple(
                int(np.clip(voxel[d] - random.randint(0, patch_size[d] - 1),
                            0, image.shape[d] - patch_size[d]))
                for d in range(3)
            )
    if start is None:
        start = (
            _random_crop_coords(image.shape, patch_size)
            if train
            else _center_crop_coords(image.shape, patch_size)
        )

    image = _crop_array(image, start, patch_size)
    if label is not None:
        label = _crop_array(label, start, patch_size)
    return image, label


def _pad_to_shape(array: np.ndarray, target_shape: Tuple[int, int, int], value: float = 0) -> np.ndarray:
    pads = []
    for dim, target in zip(array.shape, target_shape):
        total = max(target - dim, 0)
        before = total // 2
        after = total - before
        pads.append((before, after))
    return np.pad(array, pads, mode="constant", constant_values=value)


def _random_crop_coords(shape: Tuple[int, int, int], patch_size: Tuple[int, int, int]) -> Tuple[int, int, int]:
    coords = []
    for dim, patch in zip(shape, patch_size):
        if dim <= patch:
            coords.append(0)
        else:
            coords.append(random.randint(0, dim - patch))
    return tuple(coords)


def _center_crop_coords(shape: Tuple[int, int, int], patch_size: Tuple[int, int, int]) -> Tuple[int, int, int]:
    coords = []
    for dim, patch in zip(shape, patch_size):
        coords.append(max((dim - patch) // 2, 0))
    return tuple(coords)


def _crop_array(array: np.ndarray, start: Tuple[int, int, int], patch_size: Tuple[int, int, int]) -> np.ndarray:
    h0, w0, d0 = start
    ph, pw, pd = patch_size
    return array[h0:h0 + ph, w0:w0 + pw, d0:d0 + pd]


def _fit_and_crop(
    image: np.ndarray,
    label: np.ndarray | None,
    patch_size: Tuple[int, int, int],
    random_crop: bool,
) -> Tuple[np.ndarray, np.ndarray | None]:
    image = _pad_to_shape(image, patch_size, value=0)
    if label is not None:
        label = _pad_to_shape(label, patch_size, value=0)

    start = _random_crop_coords(image.shape, patch_size) if random_crop else _center_crop_coords(image.shape, patch_size)
    image = _crop_array(image, start, patch_size)
    if label is not None:
        label = _crop_array(label, start, patch_size)
    return image, label


def _split_samples(samples: list, split: str, val_ratio: float, test_ratio: float, seed: int):
    if split == "all":
        return samples
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")
    if not samples:
        return samples

    shuffled = list(samples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    total = len(shuffled)

    if total == 1:
        train_samples = shuffled
        val_samples = []
        test_samples = []
    elif total == 2:
        val_count = 1 if val_ratio > 0 else 0
        train_count = max(total - val_count, 1)
        train_samples = shuffled[:train_count]
        val_samples = shuffled[train_count:train_count + val_count]
        test_samples = []
    else:
        val_count = max(1, int(round(total * val_ratio))) if val_ratio > 0 else 0
        test_count = max(1, int(round(total * test_ratio))) if test_ratio > 0 else 0
        while val_count + test_count >= total:
            if test_count >= val_count and test_count > 0:
                test_count -= 1
            elif val_count > 0:
                val_count -= 1
            else:
                break
        test_samples = shuffled[:test_count]
        val_samples = shuffled[test_count:test_count + val_count]
        train_samples = shuffled[test_count + val_count:]

    split_map = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }
    if split not in split_map:
        raise ValueError(f"Unsupported split: {split}")
    selected = split_map[split]
    if not selected:
        raise RuntimeError(f"Split '{split}' is empty. Please adjust val/test ratios or dataset size.")
    return selected


# ─── Protocol splits & manifests ─────────────────────────────────────────────

def load_split_ids(split_json: str, split_name: str) -> List[int]:
    """Read a case-id list from one of the authoritative split JSONs."""
    path = Path(split_json)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if split_name not in data:
        raise KeyError(f"Split '{split_name}' missing from {path} (keys: {list(data)})")
    return [int(v) for v in data[split_name]]


def read_manifest(path: str) -> dict:
    """Load a manifest CSV keyed by case id (used only for reporting/metadata)."""
    import csv

    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[int(row["case"])] = row
    return rows


class ATLASMRIDataset(Dataset):
    """ATLAS 2023 liver T1 contrast-enhanced MRI (source domain, 3 classes).

    Every volume is reoriented with ``nibabel.as_closest_canonical`` and
    resampled to a common physical spacing (linear for the image, nearest
    neighbour for the label) so that source and target patches cover the same
    physical field of view. Intensities are normalised per case with percentile
    clipping + z-score on non-zero voxels; the CT HU window is never applied.

    The resampled volumes are cached as ``.npy`` on disk, which keeps training
    compute-bound instead of re-running interpolation every epoch.
    """

    def __init__(
        self,
        root: str,
        split_json: str,
        split_name: str = "train",
        patch_size: Tuple[int, int, int] = (128, 128, 64),
        spacing: Tuple[float, float, float] = (1.0, 1.0, 2.0),
        train: bool = True,
        clip_percentiles: Tuple[float, float] = (1.0, 99.0),
        zscore: bool = True,
        cache_dir: str | None = None,
        tumor_center_prob: float = 0.5,
        num_classes: int = 3,
        case_ids: List[int] | None = None,
    ):
        self.root = Path(root)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.spacing = tuple(float(s) for s in spacing)
        self.train = train
        self.clip_percentiles = tuple(clip_percentiles)
        self.zscore = zscore
        self.tumor_center_prob = tumor_center_prob
        self.num_classes = num_classes
        self.split_name = split_name

        self.images_dir = self.root / "imagesTr"
        self.labels_dir = self.root / "labelsTr"
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"ATLAS imagesTr not found: {self.images_dir}")

        ids = list(case_ids) if case_ids is not None else load_split_ids(split_json, split_name)

        self.samples = []
        for case_id in ids:
            image_path = self.images_dir / f"im{case_id}.nii.gz"
            label_path = self.labels_dir / f"lb{case_id}.nii.gz"
            if not image_path.exists() or not label_path.exists():
                raise FileNotFoundError(
                    f"ATLAS case {case_id} incomplete: {image_path.name} / {label_path.name}"
                )
            self.samples.append((case_id, image_path, label_path))
        if not self.samples:
            raise RuntimeError(f"ATLAS split '{split_name}' is empty")

        base_cache = Path(cache_dir) if cache_dir is not None else self.root / "_cache"
        tag = "sp" + "x".join(f"{s:g}" for s in self.spacing)
        self.image_cache_dir = base_cache / "atlas" / tag / "images"
        self.label_cache_dir = base_cache / "atlas" / tag / "labels"

    # ── Volume cache ──────────────────────────────────────────────────────────

    def _build_image(self, image_path: Path) -> np.ndarray:
        image = nib.as_closest_canonical(nib.load(str(image_path)))
        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
        array = image.get_fdata(dtype=np.float32)
        array = _resample_to_spacing(array, spacing, self.spacing)
        if self.zscore:
            array = _normalize_mri_zscore(array, self.clip_percentiles)
        return np.ascontiguousarray(array, dtype=np.float32)

    def _build_label(self, label_path: Path, image_path: Path) -> np.ndarray:
        reference = nib.as_closest_canonical(nib.load(str(image_path)))
        spacing = tuple(float(z) for z in reference.header.get_zooms()[:3])
        label = nib.as_closest_canonical(nib.load(str(label_path)))
        array = np.asarray(label.dataobj).astype(np.uint8)
        if tuple(array.shape) != tuple(reference.shape):
            raise ValueError(
                f"ATLAS label grid {array.shape} != image grid {reference.shape} for {label_path.name}"
            )
        array = _resample_to_spacing(array, spacing, self.spacing, is_label=True)
        array = np.clip(np.rint(array), 0, self.num_classes - 1).astype(np.uint8)
        return np.ascontiguousarray(array)

    def load_volume(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Full resampled (image, label) volume, used for caching/evaluation."""
        case_id, image_path, label_path = self.samples[index]
        image = _cached_array(
            self.image_cache_dir / f"atlas_{case_id:03d}.npy",
            lambda: self._build_image(image_path),
        )
        label = _cached_array(
            self.label_cache_dir / f"atlas_{case_id:03d}.npy",
            lambda: self._build_label(label_path, image_path),
        )
        return np.asarray(image, dtype=np.float32), np.asarray(label, dtype=np.uint8)

    # ── Dataset API ───────────────────────────────────────────────────────────

    @property
    def case_ids(self) -> List[int]:
        return [s[0] for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image, label = self.load_volume(index)
        image, label = _fit_and_crop_tumor_aware(
            image=image,
            label=label,
            patch_size=self.patch_size,
            train=self.train,
            tumor_prob=self.tumor_center_prob if self.train else 0.0,
        )
        image = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float()
        label = torch.from_numpy(np.ascontiguousarray(label)).long()
        return image, label


# ─── Legacy / generic volume dataset ─────────────────────────────────────────

class NiftiVolumeDataset(Dataset):
    """Volumetric medical volume dataset (CT or MRI) with paired labels.

    Supports two on-disk layouts (detected automatically):
      - "msd"  : <root>/train/imagesTr + <root>/train/labelsTr  (ATLAS style),
                 falling back to <root>/imagesTr + <root>/labelsTr
      - "lits" : flat <root>/volume-*.nii[.gz|.zip] + segmentation-*.nii[.gz|.zip]
    Images and labels are paired by the first numeric id in the file name.
    """

    def __init__(
        self,
        root: str,
        patch_size: Tuple[int, int, int],
        split: str = "train",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        hu_min: float = -200.0,
        hu_max: float = 250.0,
        zip_cache_dir: str | None = None,
        include_label: bool = True,
        norm_mode: str = "hu",
        norm_percentiles: Tuple[float, float] = (1.0, 99.0),
        case_ids: List[int] | None = None,
        spacing: Tuple[float, float, float] | None = None,
        cache_dir: str | None = None,
    ):
        self.root = Path(root)
        self.patch_size = tuple(patch_size)
        self.split = split
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.zip_cache_dir = Path(zip_cache_dir) if zip_cache_dir is not None else self.root / "_cache"
        self.include_label = include_label
        self.norm_mode = norm_mode
        self.norm_percentiles = tuple(norm_percentiles)
        self.spacing = tuple(float(s) for s in spacing) if spacing is not None else None
        # Guard for the adaptation pool: no label may ever reach the training loop.
        self.forbid_label = False
        self.label_reads = 0

        if not self.root.exists():
            raise FileNotFoundError(f"CT dataset root not found: {self.root}")

        images_dir, labels_dir, self.layout = _detect_ct_layout(self.root)
        if self.layout == "msd":
            volume_files = sorted([p for p in images_dir.iterdir() if p.is_file() and _is_nifti_file(p)])
            label_files = sorted([p for p in labels_dir.iterdir() if p.is_file() and _is_nifti_file(p)])
        else:
            volume_files = sorted([p for p in self.root.iterdir() if p.is_file() and p.name.startswith("volume-") and _is_nifti_file(p)])
            label_files = sorted([p for p in self.root.iterdir() if p.is_file() and p.name.startswith("segmentation-") and _is_nifti_file(p)])

        label_map = {_numeric_stem_id(p.name): p for p in label_files}
        pairs = []
        for volume_path in volume_files:
            case_id = _numeric_stem_id(volume_path.name)
            label_path = label_map.get(case_id)
            if case_id is not None and label_path is not None:
                pairs.append((case_id, volume_path, label_path))

        if not pairs:
            raise RuntimeError(f"No paired CT image/label files found under: {self.root}")

        pairs.sort(key=lambda x: x[0])
        if case_ids is not None:
            # Authoritative split file: ignore the ratio-based random split.
            wanted = {int(c) for c in case_ids}
            pairs = [p for p in pairs if p[0] in wanted]
            missing = wanted - {p[0] for p in pairs}
            if missing:
                raise FileNotFoundError(f"Split case ids missing under {self.root}: {sorted(missing)}")
            pairs.sort(key=lambda x: case_ids.index(x[0]))
            self.samples = pairs
        else:
            self.samples = _split_samples(pairs, split=split, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

        base_cache = Path(cache_dir) if cache_dir is not None else self.zip_cache_dir
        if self.spacing is None:
            self.image_cache_dir = None
            self.label_cache_dir = None
        else:
            tag = "sp" + "x".join(f"{s:g}" for s in self.spacing)
            self.image_cache_dir = base_cache / "lits" / tag / "images"
            self.label_cache_dir = base_cache / "lits" / tag / "labels"

    # ── Volume cache (only active when ``spacing`` is given) ──────────────────

    def _build_image(self, image_path: Path) -> np.ndarray:
        real_path = _resolve_nifti_path(image_path, cache_dir=self.zip_cache_dir / "ct_images")
        image = nib.load(str(real_path))
        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
        array = np.asarray(image.dataobj, dtype=np.int16)
        array = _resample_to_spacing(array, spacing, self.spacing)
        array = np.clip(np.rint(array), -1024, 3071).astype(np.int16)
        return np.ascontiguousarray(array)

    def _build_label(self, label_path: Path, image_path: Path) -> np.ndarray:
        ref_shape, ref_spacing = _reference_grid(image_path, cache_dir=self.zip_cache_dir / "ct_images")
        real_path = _resolve_nifti_path(label_path, cache_dir=self.zip_cache_dir / "ct_labels")
        array = np.asarray(nib.load(str(real_path)).dataobj).astype(np.uint8)
        if tuple(array.shape) != ref_shape:
            raise ValueError(
                f"Label grid {array.shape} does not match image grid {ref_shape} for {label_path.name}"
            )
        array = _resample_to_spacing(array, ref_spacing, self.spacing, is_label=True)
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(array)

    def load_volume(self, index: int) -> Tuple[np.ndarray, np.ndarray | None]:
        """Full normalised volume (and label when available) for evaluation."""
        case_id, image_path, label_path = self.samples[index]
        if self.image_cache_dir is None:
            image = _load_nifti(image_path, cache_dir=self.zip_cache_dir / "ct_images")
        else:
            image = _cached_array(
                self.image_cache_dir / f"lits_{case_id:03d}.npy",
                lambda: self._build_image(image_path),
            ).astype(np.float32)

        if self.norm_mode == "robust":
            image = _normalize_robust(image, *self.norm_percentiles)
        else:
            image = _clip_and_normalize_ct(image, self.hu_min, self.hu_max)

        label = None
        if self.include_label:
            if self.label_cache_dir is None:
                label = _load_nifti(label_path, cache_dir=self.zip_cache_dir / "ct_labels")
            else:
                label = _cached_array(
                    self.label_cache_dir / f"lits_{case_id:03d}.npy",
                    lambda: self._build_label(label_path, image_path),
                )
            label = np.asarray(np.rint(label), dtype=np.int64)
            self.label_reads += 1
        return np.asarray(image, dtype=np.float32), label

    @property
    def case_ids(self) -> List[int]:
        return [s[0] for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image, label = self.load_volume(index)
        if self.forbid_label and label is not None:
            raise RuntimeError(
                f"Unlabeled adaptation pool returned a label for case {self.samples[index][0]}"
            )

        image, label = _fit_and_crop_tumor_aware(
            image=image,
            label=label,
            patch_size=self.patch_size,
            train=self.split == "train",
            tumor_prob=0.0,
        )

        image = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float()
        if label is not None:
            return image, torch.from_numpy(np.ascontiguousarray(label)).long()
        return image


# Backwards-compatible alias (this class used to handle CT volumes only).
LiTSCTDataset = NiftiVolumeDataset


class MRITargetDataset(Dataset):
    def __init__(
        self,
        root: str,
        patch_size: Tuple[int, int, int],
        dcm_subdir: str = "dcm",
        nii_subdir: str = "nii",
        split: str = "train",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        include_label: bool = False,
    ):
        self.root = Path(root)
        self.patch_size = tuple(patch_size)
        self.dcm_dir = self.root / dcm_subdir
        self.nii_dir = self.root / nii_subdir
        self.split = split
        self.include_label = include_label

        if not self.dcm_dir.exists():
            raise FileNotFoundError(f"MRI dcm directory not found: {self.dcm_dir}")
        if not self.nii_dir.exists():
            raise FileNotFoundError(f"MRI nii directory not found: {self.nii_dir}")

        label_map = {}
        for p in self.nii_dir.iterdir():
            if p.is_file() and _is_nifti_file(p):
                label_map[_strip_medical_suffix(p.name)] = p

        samples = []
        for case_dir in sorted([p for p in self.dcm_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
            for series_dir in sorted([p for p in case_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
                label_path = label_map.get(series_dir.name)
                if label_path is not None:
                    samples.append((case_dir.name, series_dir, label_path))

        if not samples:
            raise RuntimeError(f"No paired MRI dcm/nii samples found under: {self.root}")

        self.samples = _split_samples(samples, split=split, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        _case_name, series_dir, label_path = self.samples[index]
        image = _load_dicom_series(series_dir)
        image = _normalize_mri(image)
        label = _load_nifti(label_path) if self.include_label else None
        if label is not None:
            label = np.asarray(label, dtype=np.int64)
            if image.shape != label.shape:
                raise ValueError(
                    f"MRI image/label shape mismatch for {series_dir.name}: "
                    f"image={image.shape}, label={label.shape}"
                )

        image, label = _fit_and_crop(
            image=image,
            label=label,
            patch_size=self.patch_size,
            random_crop=self.split == "train",
        )
        image = torch.from_numpy(image).unsqueeze(0).float()
        if self.include_label:
            return image, torch.from_numpy(label).long()
        return image


def build_datasets(cfg, smoke: bool = False):
    patch_size = (64, 64, 32) if smoke else tuple(cfg.patch_size)

    # ── Source domain: ATLAS MRI training set (labelled, MSD-style layout) ────
    atlas_val_ratio   = getattr(cfg, "atlas_val_ratio", 0.1)
    atlas_test_ratio  = getattr(cfg, "atlas_test_ratio", 0.1)
    atlas_norm_mode   = getattr(cfg, "atlas_norm_mode", "robust")
    atlas_percentiles = getattr(cfg, "atlas_norm_percentiles", (1.0, 99.0))

    source_train = NiftiVolumeDataset(
        root=cfg.atlas_data_root,
        patch_size=patch_size,
        split="train",
        val_ratio=atlas_val_ratio,
        test_ratio=atlas_test_ratio,
        seed=cfg.seed,
        norm_mode=atlas_norm_mode,
        norm_percentiles=atlas_percentiles,
        include_label=True,
    )
    source_val = NiftiVolumeDataset(
        root=cfg.atlas_data_root,
        patch_size=patch_size,
        split="val",
        val_ratio=atlas_val_ratio,
        test_ratio=atlas_test_ratio,
        seed=cfg.seed,
        norm_mode=atlas_norm_mode,
        norm_percentiles=atlas_percentiles,
        include_label=True,
    )
    source_test = NiftiVolumeDataset(
        root=cfg.atlas_data_root,
        patch_size=patch_size,
        split="test",
        val_ratio=atlas_val_ratio,
        test_ratio=atlas_test_ratio,
        seed=cfg.seed,
        norm_mode=atlas_norm_mode,
        norm_percentiles=atlas_percentiles,
        include_label=True,
    )
    target_train = NiftiVolumeDataset(
        root=cfg.ct_data_root,
        patch_size=patch_size,
        split="train",
        val_ratio=cfg.ct_val_ratio,
        test_ratio=cfg.ct_test_ratio,
        seed=cfg.seed,
        hu_min=cfg.ct_hu_min,
        hu_max=cfg.ct_hu_max,
        zip_cache_dir=cfg.ct_zip_cache_dir,
        include_label=False,
    )
    target_val = NiftiVolumeDataset(
        root=cfg.ct_data_root,
        patch_size=patch_size,
        split="val",
        val_ratio=cfg.ct_val_ratio,
        test_ratio=cfg.ct_test_ratio,
        seed=cfg.seed,
        hu_min=cfg.ct_hu_min,
        hu_max=cfg.ct_hu_max,
        zip_cache_dir=cfg.ct_zip_cache_dir,
        include_label=True,
    )
    target_test = NiftiVolumeDataset(
        root=cfg.ct_data_root,
        patch_size=patch_size,
        split="test",
        val_ratio=cfg.ct_val_ratio,
        test_ratio=cfg.ct_test_ratio,
        seed=cfg.seed,
        hu_min=cfg.ct_hu_min,
        hu_max=cfg.ct_hu_max,
        zip_cache_dir=cfg.ct_zip_cache_dir,
        include_label=True,
    )
    return {
        "source_train": source_train,
        "source_val": source_val,
        "source_test": source_test,
        "target_train": target_train,
        "target_val": target_val,
        "target_test": target_test,
    }


# ─── atlas_lits protocol ─────────────────────────────────────────────────────

def dataset_label_histogram(dataset, num_classes: int = 3) -> dict:
    """Total voxel count per class over all cases of a labelled dataset."""
    hist = {c: 0 for c in range(num_classes)}
    for index in range(len(dataset)):
        _image, label = dataset.load_volume(index)
        values, counts = np.unique(label, return_counts=True)
        for value, count in zip(values.tolist(), counts.tolist()):
            if 0 <= int(value) < num_classes:
                hist[int(value)] += int(count)
    return hist


def count_tumor_positive(dataset, tumor_class: int = 2) -> int:
    """Number of cases whose volume contains at least one tumour voxel."""
    positive = 0
    for index in range(len(dataset)):
        _image, label = dataset.load_volume(index)
        positive += int((label == tumor_class).any())
    return positive


def build_datasets_atlas_lits(cfg, smoke: bool = False, logger=None):
    """Build the same-organ MRI→CT UDA datasets from the authoritative splits.

    Returns ``(source_train, source_val, target_train, target_test)`` where
    ``target_train`` is the unlabelled adaptation pool (105 LiTS cases).
    """
    def emit(message: str):
        if logger is not None:
            logger.info(message)
        else:
            print(message)
    patch_size = tuple(cfg.patch_size)
    spacing = tuple(cfg.target_spacing)
    splits_dir = Path(cfg.splits_dir)
    atlas_split = splits_dir / cfg.atlas_split_json
    lits_split = splits_dir / cfg.lits_split_json
    cache_dir = cfg.preproc_cache_dir

    atlas_train_ids = load_split_ids(str(atlas_split), "train")
    atlas_val_ids = load_split_ids(str(atlas_split), "val")
    lits_adapt_ids = load_split_ids(str(lits_split), "adapt")
    lits_test_ids = load_split_ids(str(lits_split), "test")

    # Hard constraint: adaptation pool and test set must be patient-disjoint.
    assert set(lits_adapt_ids).isdisjoint(set(lits_test_ids)), (
        "adaptation and test case ids overlap: "
        f"{sorted(set(lits_adapt_ids) & set(lits_test_ids))}"
    )
    assert set(atlas_train_ids).isdisjoint(set(atlas_val_ids)), (
        f"ATLAS train/val overlap: {sorted(set(atlas_train_ids) & set(atlas_val_ids))}"
    )

    if smoke:
        atlas_train_ids = atlas_train_ids[:4]
        atlas_val_ids = atlas_val_ids[:2]
        lits_adapt_ids = lits_adapt_ids[:4]
        lits_test_ids = lits_test_ids[:2]

    source_train = ATLASMRIDataset(
        root=cfg.atlas_root,
        split_json=str(atlas_split),
        split_name="train",
        patch_size=patch_size,
        spacing=spacing,
        train=True,
        clip_percentiles=tuple(cfg.mri_clip_percentiles),
        zscore=bool(cfg.mri_zscore),
        cache_dir=cache_dir,
        tumor_center_prob=float(cfg.tumor_center_prob),
        num_classes=cfg.num_classes,
        case_ids=atlas_train_ids,
    )
    source_val = ATLASMRIDataset(
        root=cfg.atlas_root,
        split_json=str(atlas_split),
        split_name="val",
        patch_size=patch_size,
        spacing=spacing,
        train=False,
        clip_percentiles=tuple(cfg.mri_clip_percentiles),
        zscore=bool(cfg.mri_zscore),
        cache_dir=cache_dir,
        tumor_center_prob=0.0,
        num_classes=cfg.num_classes,
        case_ids=atlas_val_ids,
    )
    target_train = NiftiVolumeDataset(
        root=cfg.lits_root,
        patch_size=patch_size,
        split="train",
        seed=cfg.seed,
        hu_min=cfg.ct_hu_min,
        hu_max=cfg.ct_hu_max,
        zip_cache_dir=cfg.ct_zip_cache_dir,
        include_label=False,
        case_ids=lits_adapt_ids,
        spacing=spacing,
        cache_dir=cache_dir,
    )
    target_train.forbid_label = True
    target_test = NiftiVolumeDataset(
        root=cfg.lits_root,
        patch_size=patch_size,
        split="test",
        seed=cfg.seed,
        hu_min=cfg.ct_hu_min,
        hu_max=cfg.ct_hu_max,
        zip_cache_dir=cfg.ct_zip_cache_dir,
        include_label=True,
        case_ids=lits_test_ids,
        spacing=spacing,
        cache_dir=cache_dir,
    )

    assert target_train.include_label is False, "adaptation pool must be unlabelled"

    n_src_pos = count_tumor_positive(source_train)
    n_src_val_pos = count_tumor_positive(source_val)
    n_tgt_pos = count_tumor_positive(target_test)

    emit(
        f"Loaded datasets | source train={len(source_train)}  source val={len(source_val)}  "
        f"target adapt={len(target_train)}  target test={len(target_test)}"
    )
    emit(f"[atlas_lits] spacing={spacing}  patch={patch_size}  cache={cache_dir}")
    emit(
        f"[atlas_lits] tumour-positive cases | source train={n_src_pos}/{len(source_train)}  "
        f"source val={n_src_val_pos}/{len(source_val)}  target test={n_tgt_pos}/{len(target_test)}"
    )
    emit(f"[atlas_lits] ATLAS source train label histogram: {dataset_label_histogram(source_train, cfg.num_classes)}")
    emit(f"[atlas_lits] ATLAS source val   label histogram: {dataset_label_histogram(source_val, cfg.num_classes)}")
    emit(f"[atlas_lits] LiTS  target test  label histogram: {dataset_label_histogram(target_test, cfg.num_classes)}")

    return source_train, source_val, target_train, target_test


def build_splits(cfg, smoke: bool = False, logger=None) -> dict:
    """Protocol dispatcher used by the training / evaluation entry points."""
    protocol = getattr(cfg, "protocol", "crc_lits")
    if protocol == "atlas_lits":
        source_train, source_val, target_train, target_test = build_datasets_atlas_lits(
            cfg, smoke=smoke, logger=logger
        )
        return {
            "source_train": source_train,
            "source_val": source_val,
            "target_train": target_train,
            "target_test": target_test,
        }
    if protocol == "crc_lits":
        return build_datasets(cfg, smoke=smoke)
    raise ValueError(f"Unknown protocol: {protocol}")
