"""Framework-figure assets for the ATLAS source domain.

Renders ATLAS T1 MRI thumbnails that stand in for the source-domain images of
the framework diagram:

  - atlas_axial_slice.png          single axial slice, body-cropped, black background
  - atlas_axial_256.png            same at thumbnail resolution
  - atlas_axial_mask_overlay.png   same slice with liver / tumour overlay (optional)
  - atlas_volume_block.png         isometric 3D cube in the style of the original
                                   "3D Volumetric MRI" icon (axial top face,
                                   coronal / sagittal side faces); RGBA

Usage:
  python make_framework_assets.py --case 45 --slice 64 --out visualizations/framework_atlas
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from config import Config
from datasets import ATLASMRIDataset, load_split_ids
from visualize import _mask_overlay


# ─── helpers ─────────────────────────────────────────────────────────────────

def _largest_component(mask: np.ndarray) -> np.ndarray:
    mask = ndimage.binary_opening(mask, iterations=1)
    labelled, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, labelled, range(1, n + 1))
        mask = labelled == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(mask)


def _body_mask(array: np.ndarray, background: float, thr: float = 0.08) -> np.ndarray:
    return _largest_component(np.abs(array - background) > thr)


def _display(array: np.ndarray, body_mask: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    values = array[body_mask] if body_mask.any() else array.ravel()
    lo, hi = np.percentile(values, [low, high])
    out = np.clip((array - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    out[~body_mask] = 0.0
    return out.astype(np.float32)


def _crop_square(disp: np.ndarray, mask: np.ndarray, margin: float = 0.04):
    xs = np.where(mask.any(axis=1))[0]
    ys = np.where(mask.any(axis=0))[0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h, w = x1 - x0, y1 - y0
    side = int(round(max(h, w) * (1 + 2 * margin)))
    out = np.zeros((side, side), dtype=np.float32)
    ox = (side - w) // 2
    oy = (side - h) // 2
    out[oy:oy + h, ox:ox + w] = disp[x0:x1, y0:y1]
    return out


def _to_uint8(disp: np.ndarray) -> np.ndarray:
    return np.clip(np.round(disp * 255), 0, 255).astype(np.uint8)


def _save_gray(disp: np.ndarray, path: str, size: int) -> None:
    Image.fromarray(_to_uint8(disp), mode="L").resize((size, size), Image.LANCZOS).save(path)


# ─── perspective warp for the cube faces ─────────────────────────────────────

def _find_coeffs(dst_pts, src_pts):
    """PIL perspective coefficients mapping output (dst) pixels to input (src) pixels."""
    A, B = [], []
    for (X, Y), (x, y) in zip(dst_pts, src_pts):
        A.append([X, Y, 1, 0, 0, 0, -x * X, -x * Y])
        A.append([0, 0, 0, X, Y, 1, -y * X, -y * Y])
        B.extend([x, y])
    return tuple(np.linalg.solve(np.array(A, np.float64), np.array(B, np.float64)).tolist())


def _warp_face(src_img: Image.Image, quad, size: int, shade: float = 1.0) -> Image.Image:
    """Warp ``src_img`` onto the quadrilateral ``quad`` (TL, TR, BR, BL) of the output."""
    w, h = src_img.size
    coeffs = _find_coeffs(quad, [(0, 0), (w, 0), (w, h), (0, h)])
    warped = np.asarray(src_img.transform((size, size), Image.PERSPECTIVE, coeffs, Image.BICUBIC),
                        dtype=np.float32) * shade
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(quad, fill=255)
    rgba = np.concatenate([np.clip(warped, 0, 255),
                           np.asarray(mask, dtype=np.float32)[..., None]], axis=-1)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.putdata([tuple(v) for v in rgba.reshape(-1, 4).astype(np.uint8)])
    return out


def _render_cube(axial_sq: np.ndarray, coronal: np.ndarray, sagittal: np.ndarray,
                 out_size: int = 640, ss: int = 2) -> Image.Image:
    S = out_size * ss
    cx = S * 0.5
    top_y = S * 0.36
    half_w, half_h, depth = S * 0.30, S * 0.17, S * 0.30

    T = (cx, top_y - half_h)
    R = (cx + half_w, top_y)
    F = (cx, top_y + half_h)
    L = (cx - half_w, top_y)
    down = lambda p: (p[0], p[1] + depth)
    L2, F2, R2 = down(L), down(F), down(R)

    def as_face(arr, size=512):
        return Image.fromarray(_to_uint8(arr), mode="L").convert("RGB").resize((size, size), Image.LANCZOS)

    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    canvas.alpha_composite(_warp_face(as_face(coronal), [L, F, F2, L2], S, shade=0.72))
    canvas.alpha_composite(_warp_face(as_face(sagittal), [F, R, R2, F2], S, shade=0.88))
    top_img = as_face(axial_sq)
    canvas.alpha_composite(_warp_face(top_img, [L, T, R, F], S, shade=1.0))
    return canvas.resize((out_size, out_size), Image.LANCZOS)


# ─── main ────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(args.out, exist_ok=True)
    cfg = Config()
    split_json = os.path.join(cfg.splits_dir, cfg.atlas_split_json)
    ds = ATLASMRIDataset(
        root=cfg.atlas_root, split_json=split_json, split_name=args.split,
        patch_size=tuple(cfg.patch_size), spacing=tuple(cfg.target_spacing), train=False,
        clip_percentiles=tuple(cfg.mri_clip_percentiles), zscore=bool(cfg.mri_zscore),
        cache_dir=cfg.preproc_cache_dir, tumor_center_prob=0.0,
        num_classes=cfg.num_classes, case_ids=load_split_ids(split_json, args.split),
    )
    index = ds.case_ids.index(int(args.case))
    image, label = ds.load_volume(index)
    D = image.shape[2]
    k = int(args.slice) if args.slice is not None else D // 2
    k = int(np.clip(k, 0, D - 1))
    background = float(np.median(image[:5, :5, :5]))
    print(f"case {args.case}: volume={image.shape}, slice={k}, background={background:.3f}")

    axial = image[:, :, k]
    mask = _body_mask(axial, background)
    disp = _display(axial, mask)
    sq = _crop_square(disp, mask)
    _save_gray(sq, os.path.join(args.out, "atlas_axial_slice.png"), 512)
    _save_gray(sq, os.path.join(args.out, "atlas_axial_256.png"), 256)

    # optional overlay variant (liver cyan / tumour orange, same colours as the panels)
    overlay = _mask_overlay(label[:, :, k])
    rgb = np.stack([disp, disp, disp], axis=-1)
    rgb = rgb * (1 - overlay[..., 3:4]) + overlay[..., :3] * overlay[..., 3:4]
    xs = np.where(mask.any(axis=1))[0]
    ys = np.where(mask.any(axis=0))[0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h, w = x1 - x0, y1 - y0
    side = int(round(max(h, w) * 1.08))
    out_rgb = np.zeros((side, side, 3), dtype=np.float32)
    ox, oy = (side - w) // 2, (side - h) // 2
    out_rgb[oy:oy + h, ox:ox + w] = rgb[x0:x1, y0:y1]
    Image.fromarray(_to_uint8(out_rgb), mode="RGB").resize((512, 512), Image.LANCZOS).save(
        os.path.join(args.out, "atlas_axial_mask_overlay.png"))

    # coronal / sagittal faces through the liver centroid
    coords = np.argwhere(label > 0)
    if coords.size:
        cx, cy, _cz = coords.mean(axis=0).astype(int)
    else:
        cx, cy = image.shape[0] // 2, image.shape[1] // 2
    cor = image[:, cy, :]
    sag = image[cx, :, :]

    def face_square(arr_2d):
        m = _body_mask(arr_2d, background)
        disp = _display(arr_2d, m)
        xs = np.where(m.any(axis=1))[0]
        ys = np.where(m.any(axis=0))[0]
        crop = disp[xs.min():xs.max() + 1, ys.min():ys.max() + 1]
        side = max(crop.shape)
        pad = np.zeros((side, side), dtype=np.float32)
        ox, oy = (side - crop.shape[1]) // 2, (side - crop.shape[0]) // 2
        pad[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        return pad

    cube = _render_cube(sq, face_square(cor), face_square(sag), out_size=args.cube_size)
    cube.save(os.path.join(args.out, "atlas_volume_block.png"))
    print("saved to", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, default=45)
    parser.add_argument("--slice", type=int, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--out", type=str, default="visualizations/framework_atlas")
    parser.add_argument("--cube-size", type=int, default=640)
    args = parser.parse_args()
    main(args)
