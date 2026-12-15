"""Segmentation metrics (Dice, IoU, clDice) and basement-membrane quantification
(thickness, length, continuity, interruptions, irregularity) in physical units."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import exposure, filters, measure, morphology

def _rso(mask, size):
    """remove_small_objects across scikit-image versions (min_size deprecated in 0.26)."""
    import warnings
    from skimage import morphology as _m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return _m.remove_small_objects(mask, size)



def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else 2 * (pred & gt).sum() / s


def iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    u = (pred | gt).sum()
    return 1.0 if u == 0 else (pred & gt).sum() / u


def cldice(pred, gt):
    """Centreline Dice: topology-aware overlap of skeletons with the other mask."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    sp, sg = morphology.skeletonize(pred), morphology.skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def seg_scores(pred, gt) -> dict:
    return {"dice": float(dice(pred, gt)), "iou": float(iou(pred, gt)), "cldice": float(cldice(pred, gt))}


def _endpoints(skel):
    k = np.ones((3, 3), int)
    nb = ndi.convolve(skel.astype(int), k, mode="constant") - 1
    return np.argwhere(skel & (nb == 1))


def quantify(mask: np.ndarray, px_nm: float, max_gap_nm: float = 1500.0,
             min_len_nm: float = 300.0) -> dict:
    """Thickness along the skeleton, length, continuity and interruptions.

    - thickness: 2 x distance-to-background sampled on the skeleton (nm)
    - interruptions: pairs of skeleton end points from different segments closer than max_gap_nm
    - continuity_index: length of the longest segment / total length (1 = one continuous membrane)
    - irregularity_cv: coefficient of variation of thickness
    """
    mask = _rso(mask.astype(bool), 10)
    skel = morphology.skeletonize(mask)
    lab = measure.label(skel, connectivity=2)
    # drop short skeleton pieces (noise)
    min_len_px = min_len_nm / px_nm
    sizes = np.bincount(lab.ravel())
    keep = np.where(sizes >= min_len_px)[0]
    keep = keep[keep > 0]
    skel = np.isin(lab, keep)
    lab = measure.label(skel, connectivity=2)
    dist = ndi.distance_transform_edt(mask)
    t = 2 * dist[skel] * px_nm
    seg_len = np.bincount(lab.ravel())[1:] * px_nm / 1000.0  # µm
    total = float(seg_len.sum())
    ends = _endpoints(skel)
    gaps = []
    if len(ends) > 1:
        tree = cKDTree(ends)
        pairs = tree.query_pairs(max_gap_nm / px_nm)
        used = set()
        for i, j in sorted(pairs, key=lambda p: np.linalg.norm(ends[p[0]] - ends[p[1]])):
            if i in used or j in used:
                continue
            if lab[tuple(ends[i])] != lab[tuple(ends[j])]:
                gaps.append(np.linalg.norm(ends[i] - ends[j]) * px_nm)
                used |= {i, j}
    return {
        "thickness_mean_nm": float(t.mean()) if t.size else np.nan,
        "thickness_median_nm": float(np.median(t)) if t.size else np.nan,
        "thickness_std_nm": float(t.std()) if t.size else np.nan,
        "thickness_p10_nm": float(np.percentile(t, 10)) if t.size else np.nan,
        "thickness_p90_nm": float(np.percentile(t, 90)) if t.size else np.nan,
        "irregularity_cv": float(t.std() / t.mean()) if t.size and t.mean() > 0 else np.nan,
        "total_length_um": total,
        "n_segments": int(lab.max()),
        "continuity_index": float(seg_len.max() / total) if total > 0 else np.nan,
        "n_interruptions": len(gaps),
        "interruptions_per_10um": float(10 * len(gaps) / total) if total > 0 else np.nan,
        "mean_gap_nm": float(np.mean(gaps)) if gaps else 0.0,
    }


def ridge_baseline(img: np.ndarray, px_nm: float, min_size: int = 40) -> np.ndarray:
    """Classical baseline from the starter notebook (Sato ridge filter + Otsu)."""
    sigmas = np.array([20, 40, 60]) / px_nm
    eq = exposure.equalize_adapthist(np.clip(img, 0, 1))
    ridge = filters.sato(eq, sigmas=sigmas, black_ridges=True)
    mask = ridge > filters.threshold_otsu(ridge)
    return _rso(mask, min_size)
