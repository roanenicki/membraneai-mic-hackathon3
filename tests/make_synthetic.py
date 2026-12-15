"""Build a fake dataset that mimics the NOMAD layout, to test the pipeline end to end.
TEM-like images (15.61 nm/px) with a dark wavy band (~60 nm), gaps, and dark distractor lines;
'*_Basallamina.tif' copies with the band traced in red, like an organizer annotation."""
import os, sys
import numpy as np, tifffile
from scipy import ndimage as ndi

def make(out, n_tem=6, n_sbf=2, seed=0):
    rng = np.random.default_rng(seed)
    for mod, n, px, size in (("TEM_TIF_files", n_tem, 15.61, (1024, 1100)), ("SBFSEM TIF_Files", n_sbf, 7.0, (1400, 1300))):
        os.makedirs(os.path.join(out, mod), exist_ok=True)
        for i in range(n):
            H, W = size
            yy, xx = np.mgrid[0:H, 0:W]
            bg = ndi.gaussian_filter(rng.normal(0.62, 0.12, (H, W)), 3) + 0.1 * np.sin(xx / rng.uniform(80, 200))
            y0 = rng.uniform(0.3, 0.7) * H
            curve = y0 + rng.uniform(40, 120) * np.sin(xx / rng.uniform(120, 300) + rng.uniform(0, 6))
            half = (60 / px) / 2 * (1 + 0.3 * np.sin(xx / 50))  # ~60 nm thick, irregular
            band = np.abs(yy - curve) < half
            for g in range(rng.integers(1, 4)):  # interruptions
                c = rng.integers(100, W - 100); band[:, c:c + rng.integers(10, 40)] = False
            dist = np.zeros_like(band)  # distractors: thin dark straight lines (collagen-like)
            for d in range(4):
                a, b = rng.uniform(-1, 1), rng.uniform(0, H)
                dist |= np.abs(yy - (a * xx + b)) < (25 / px) / 2
            img = bg.copy(); img[dist] -= 0.25; img[band] -= 0.35
            img = np.clip(ndi.gaussian_filter(img, 1) + rng.normal(0, 0.05, img.shape), 0, 1)
            u8 = (img * 255).astype(np.uint8)
            tag = "SBF" if "SBF" in mod else "Os80_IIb"
            name = f"{tag}_{i + 1:02d}"
            tifffile.imwrite(os.path.join(out, mod, name + ".TIF"), u8)
            if i < (4 if "TEM" in mod else 2):
                rgb = np.stack([u8] * 3, -1); rgb[band] = (255, 0, 0)
                tifffile.imwrite(os.path.join(out, mod, name + "_Basallamina.tif"), rgb)

if __name__ == "__main__":
    make(sys.argv[1])
