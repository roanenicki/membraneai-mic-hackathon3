"""Data loading for challenge 1.11 (basement membrane segmentation).

Sources of training masks, in order of priority:
  1. Team masks: PNG files in a masks folder, named like the raw image stem
     (``Os80_IIb_01.png`` or ``Os80_IIb_01_mask.png``), full image size, 0/255.
  2. Crop pairs: ``<name>_img.png`` + ``<name>_mask.png`` in a crops folder
     (pixel size given by ``<name>`` containing 'SBF' or not).
  3. Organizer annotations: ``*_Basallamina.tif`` images where the basal lamina
     is drawn on top of the raw image. The mask is read from coloured pixels,
     or from the difference with the matching raw image.

Always check the extracted masks visually with ``save_mask_preview`` before training:
the format of the organizer annotations was not documented publicly.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import io as skio
from skimage import morphology, transform

PIXEL_NM = {"TEM": 15.61, "SBFSEM": 7.0}  # nm per pixel (challenge README)
ANNOT_RE = re.compile(r"[ _\-]*basal+a?mina$", re.IGNORECASE)  # also catches the misspelt "Basallmina"
IMG_EXT = (".tif", ".tiff", ".png")

def _rso(mask, size):
    """remove_small_objects across scikit-image versions (min_size deprecated in 0.26)."""
    import warnings
    from skimage import morphology as _m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return _m.remove_small_objects(mask, size)



def modality(path: str) -> str:
    return "SBFSEM" if "SBF" in path.upper() else "TEM"


def read_gray(path: str) -> np.ndarray:
    """Read an image as float32 in [0, 1], 2D."""
    img = tifffile.imread(path) if path.lower().endswith((".tif", ".tiff")) else skio.imread(path)
    img = np.asarray(img)
    while img.ndim > 3:  # stacks: keep first plane
        img = img[0]
    if img.ndim == 3:
        if img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
            img = np.moveaxis(img, 0, -1)
        img = img[..., :3].mean(-1) if img.shape[-1] >= 3 else img[..., 0]
    img = img.astype(np.float32)
    mx = 65535.0 if img.max() > 255 else 255.0
    return img / mx


def read_raw_any(path: str) -> np.ndarray:
    img = tifffile.imread(path) if path.lower().endswith((".tif", ".tiff")) else skio.imread(path)
    img = np.asarray(img)
    while img.ndim > 3:
        img = img[0]
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
        img = np.moveaxis(img, 0, -1)
    return img


def normalize(img: np.ndarray) -> np.ndarray:
    """Percentile normalisation to roughly zero mean, unit range."""
    lo, hi = np.percentile(img, (1, 99))
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((img - 0.5) / 0.25).astype(np.float32)


def mask_from_annotation(annot_path: str, raw_path: str | None = None,
                         chroma_thr: float = 40, diff_thr: float = 0.12,
                         line_width_px: int | None = None, fill_holes: bool = False) -> np.ndarray:
    """Extract a binary mask from an organizer-annotated image.

    - Colour annotation: pixels whose channels differ strongly (chroma > chroma_thr on 0-255).
    - Otherwise: |annotated - raw| > diff_thr (needs the raw image, same size).
    - line_width_px: if the drawing is a thin line, dilate it into a band of this width.
    """
    a = read_raw_any(annot_path).astype(np.float32)
    if a.max() > 255:
        a = a / 257.0
    mask = None
    if a.ndim == 3 and a.shape[-1] >= 3:
        chroma = a[..., :3].max(-1) - a[..., :3].min(-1)
        if (chroma > chroma_thr).mean() > 1e-5:
            mask = chroma > chroma_thr
    if mask is None:
        if raw_path is None:
            raise ValueError(f"No coloured marking in {annot_path} and no raw image to compare with")
        ag = a[..., :3].mean(-1) / 255.0 if a.ndim == 3 else a / 255.0
        raw = read_gray(raw_path)
        if raw.shape != ag.shape:
            raise ValueError(f"Shape mismatch {annot_path} {ag.shape} vs {raw_path} {raw.shape}")
        mask = np.abs(ag - raw) > diff_thr
    mask = _rso(mask, 20)
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    if line_width_px:
        skel = morphology.skeletonize(mask)
        mask = morphology.binary_dilation(skel, morphology.disk(max(1, line_width_px // 2)))
    return mask.astype(bool)


@dataclass
class Sample:
    name: str
    image: np.ndarray  # float32 [0,1], original resolution
    mask: np.ndarray | None  # bool, same shape, or None (unlabelled)
    px_nm: float
    source: str = ""
    meta: dict = field(default_factory=dict)


def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def find_images(data_dir: str) -> tuple[list[str], list[str]]:
    files = sorted(f for f in glob.glob(os.path.join(data_dir, "**", "*"), recursive=True)
                   if f.lower().endswith((".tif", ".tiff")))
    annotated = [f for f in files if ANNOT_RE.search(_stem(f))]
    raw = [f for f in files if f not in annotated]
    return raw, annotated


def load_samples(data_dir: str, masks_dir: str | None = None, crops_dir: str | None = None,
                 use_organizer: bool = True, line_width_nm: float | None = None,
                 verbose: bool = True) -> tuple[list[Sample], list[Sample]]:
    """Return (labelled, unlabelled) samples."""
    raw, annotated = find_images(data_dir)
    by_stem = {_stem(f).lower(): f for f in raw}
    labelled: dict[str, Sample] = {}

    if use_organizer:
        for a in annotated:
            base = ANNOT_RE.sub("", _stem(a)).lower()
            rp = by_stem.get(base)
            px = PIXEL_NM[modality(a)]
            lw = int(round(line_width_nm / px)) if line_width_nm else None
            try:
                m = mask_from_annotation(a, rp, line_width_px=lw)
            except ValueError as e:
                if verbose:
                    print("skip", e)
                continue
            img = read_gray(rp) if rp else read_gray(a)
            if img.shape != m.shape:
                if verbose:
                    print("skip (shape)", a)
                continue
            labelled[base] = Sample(_stem(rp or a), img, m, px, "organizer", {"annot": a, "raw": rp})

    if masks_dir and os.path.isdir(masks_dir):
        for mp in sorted(glob.glob(os.path.join(masks_dir, "*.png")) + glob.glob(os.path.join(masks_dir, "*.tif"))):
            base = re.sub(r"[_\-]?mask$", "", _stem(mp), flags=re.I).lower()
            rp = by_stem.get(base)
            if rp is None:
                continue
            m = read_gray(mp) > 0.5
            img = read_gray(rp)
            if m.shape != img.shape:
                print("skip (shape)", mp)
                continue
            labelled[base] = Sample(_stem(rp), img, m, PIXEL_NM[modality(rp)], "team", {"mask": mp, "raw": rp})

    if crops_dir and os.path.isdir(crops_dir):
        for ip in sorted(glob.glob(os.path.join(crops_dir, "*_img.png"))):
            mp = ip.replace("_img.png", "_mask.png")
            if not os.path.exists(mp):
                continue
            name = _stem(ip)[:-4]
            labelled["crop:" + name] = Sample(name, read_gray(ip), read_gray(mp) > 0.5,
                                              PIXEL_NM[modality(name)], "crop", {"img": ip})

    lab_raw = {s.meta.get("raw") for s in labelled.values()}
    unlabelled = [Sample(_stem(f), None, None, PIXEL_NM[modality(f)], "raw", {"raw": f})
                  for f in raw if f not in lab_raw]
    if verbose:
        srcs = {}
        for s in labelled.values():
            srcs[s.source] = srcs.get(s.source, 0) + 1
        print(f"{len(labelled)} labelled images {srcs}, {len(unlabelled)} unlabelled raw images")
    return list(labelled.values()), unlabelled


def rescale_to(img: np.ndarray, px_nm: float, target_nm: float, order: int = 1) -> np.ndarray:
    s = px_nm / target_nm
    if abs(s - 1) < 1e-3:
        return img
    out = transform.rescale(img.astype(np.float32), s, order=order, preserve_range=True,
                            anti_aliasing=(order > 0 and s < 1))
    return out > 0.5 if img.dtype == bool else out.astype(np.float32)


def save_mask_preview(samples: list[Sample], out_path: str, max_n: int = 8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(max_n, len(samples))
    if n == 0:
        return
    fig, axes = plt.subplots(n, 2, figsize=(10, 5 * n), squeeze=False)
    for ax, s in zip(axes, samples[:n]):
        ax[0].imshow(s.image, cmap="gray"); ax[0].set_title(f"{s.name} ({s.source})")
        ax[1].imshow(s.image, cmap="gray"); ax[1].imshow(np.ma.masked_where(~s.mask, s.mask), cmap="autumn", alpha=0.6)
        ax[1].set_title(f"mask: {100 * s.mask.mean():.2f}% of pixels")
        for a in ax:
            a.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=80); plt.close(fig)


def split_by_image(samples: list[Sample], val_frac: float = 0.25, seed: int = 0,
                   val_names: list[str] | None = None) -> tuple[list[Sample], list[Sample]]:
    """Image-level split, stratified by modality (no tile leakage)."""
    if val_names:
        v = [s for s in samples if s.name in val_names]
        return [s for s in samples if s.name not in val_names], v
    rng = np.random.default_rng(seed)
    train, val = [], []
    for mod in ("TEM", "SBFSEM"):
        group = [s for s in samples if s.px_nm == PIXEL_NM[mod]]
        idx = rng.permutation(len(group))
        k = int(round(len(group) * val_frac)) if len(group) > 1 else 0
        if len(group) >= 2:
            k = max(1, k)
        val += [group[i] for i in idx[:k]]
        train += [group[i] for i in idx[k:]]
    return train, val
