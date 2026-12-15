"""Model, tile dataset, sliding-window inference and training loop."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import Sample, normalize, read_gray, rescale_to
from .losses import DiceBCEclDice
from .metrics import ridge_baseline, seg_scores


def build_model(encoder: str = "efficientnet-b3", weights: str | None = "imagenet"):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=1, classes=1)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TileDataset(Dataset):
    """Random tiles at a common physical scale, biased towards membrane pixels."""

    def __init__(self, samples: list[Sample], target_nm: float, tile: int = 512,
                 n_per_epoch: int = 400, p_pos: float = 0.7, augment: bool = True, seed: int = 0):
        self.items = []
        for s in samples:
            img = normalize(rescale_to(s.image, s.px_nm, target_nm, order=1))
            m = rescale_to(s.mask, s.px_nm, target_nm, order=0)
            if min(img.shape) < tile:
                ph, pw = max(0, tile - img.shape[0]), max(0, tile - img.shape[1])
                img = np.pad(img, ((0, ph), (0, pw)), mode="reflect")
                m = np.pad(m, ((0, ph), (0, pw)))
            self.items.append((img, m, np.argwhere(m)))
        self.tile, self.n, self.p_pos, self.augment = tile, n_per_epoch, p_pos, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.rng.integers(1 << 31) + i)
        img, m, pos = self.items[rng.integers(len(self.items))]
        H, W, t = img.shape[0], img.shape[1], self.tile
        if len(pos) and rng.random() < self.p_pos:
            cy, cx = pos[rng.integers(len(pos))]
            y = int(np.clip(cy - t // 2 + rng.integers(-t // 4, t // 4 + 1), 0, H - t))
            x = int(np.clip(cx - t // 2 + rng.integers(-t // 4, t // 4 + 1), 0, W - t))
        else:
            y, x = rng.integers(0, H - t + 1), rng.integers(0, W - t + 1)
        a, b = img[y:y + t, x:x + t].copy(), m[y:y + t, x:x + t].astype(np.float32)
        if self.augment:
            k = rng.integers(4)
            a, b = np.rot90(a, k), np.rot90(b, k)
            if rng.random() < 0.5:
                a, b = a[:, ::-1], b[:, ::-1]
            # contrast / brightness / gamma-like jitter and noise
            a = a * rng.uniform(0.8, 1.25) + rng.uniform(-0.3, 0.3)
            if rng.random() < 0.3:
                a = a + rng.normal(0, rng.uniform(0.02, 0.15), a.shape)
        return (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32))[None])


@torch.no_grad()
def predict_prob(model, img01: np.ndarray, px_nm: float, target_nm: float, tile: int = 512,
                 overlap: float = 0.5, tta: bool = False, device=None, batch: int = 4) -> np.ndarray:
    """Sliding-window probability map, returned at the ORIGINAL resolution."""
    device = device or next(model.parameters()).device
    model.eval()
    x = normalize(rescale_to(img01, px_nm, target_nm, order=1))
    H0, W0 = x.shape
    ph, pw = max(0, tile - H0), max(0, tile - W0)
    x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    H, W = x.shape
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, H - tile + 1, step)); xs = list(range(0, W - tile + 1, step))
    if ys[-1] != H - tile: ys.append(H - tile)
    if xs[-1] != W - tile: xs.append(W - tile)
    w1 = np.sin(np.linspace(0, math.pi, tile + 2)[1:-1]) ** 2 + 1e-3
    wt = np.outer(w1, w1).astype(np.float32)
    acc = np.zeros((H, W), np.float32); den = np.zeros((H, W), np.float32)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cb = coords[i:i + batch]
        t = torch.from_numpy(np.stack([x[y:y + tile, xx:xx + tile] for y, xx in cb])[:, None]).to(device)
        p = torch.sigmoid(model(t))
        if tta:
            p = p + torch.sigmoid(model(t.flip(-1))).flip(-1)
            p = p + torch.sigmoid(model(t.flip(-2))).flip(-2)
            p = p / 3
        p = p[:, 0].float().cpu().numpy()
        for (y, xx), pi in zip(cb, p):
            acc[y:y + tile, xx:xx + tile] += pi * wt
            den[y:y + tile, xx:xx + tile] += wt
    prob = (acc / np.maximum(den, 1e-6))[:H0, :W0]
    if prob.shape != img01.shape:
        from skimage.transform import resize
        prob = resize(prob, img01.shape, order=1, preserve_range=True).astype(np.float32)
    return prob


def evaluate(model, samples: list[Sample], target_nm: float, tile: int, thr: float = 0.5,
             tta: bool = False, with_baseline: bool = False) -> dict:
    rows = []
    for s in samples:
        prob = predict_prob(model, s.image, s.px_nm, target_nm, tile, tta=tta)
        r = {"name": s.name, **seg_scores(prob > thr, s.mask)}
        if with_baseline:
            b = seg_scores(ridge_baseline(s.image, s.px_nm), s.mask)
            r.update({f"baseline_{k}": v for k, v in b.items()})
        rows.append(r)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"} if rows else {}
    return {"per_image": rows, "mean": mean}


def train(train_s: list[Sample], val_s: list[Sample], out_dir: str, encoder: str = "efficientnet-b3",
          weights: str | None = "imagenet", target_nm: float = 14.0, tile: int = 512, epochs: int = 30,
          steps_per_epoch: int = 100, batch: int = 8, lr: float = 3e-4, alpha: float = 0.3,
          warmup_epochs: int = 3, workers: int = 2, seed: int = 0, log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    dev = pick_device()
    model = build_model(encoder, weights).to(dev)
    ds = TileDataset(train_s, target_nm, tile, n_per_epoch=steps_per_epoch * batch, seed=seed)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=workers > 0)
    crit = DiceBCEclDice(alpha=alpha).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.1)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cfg = dict(encoder=encoder, weights=weights, target_nm=target_nm, tile=tile)
    best, hist = -1.0, []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0
        a = 0.0 if ep < warmup_epochs else alpha
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=use_amp):
                logits = model(x)
            loss = crit(logits.float(), y, alpha=a)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        rec = {"epoch": ep + 1, "loss": tot / len(dl), "sec": round(time.time() - t0, 1)}
        if val_s:
            ev = evaluate(model, val_s, target_nm, tile)
            rec.update({f"val_{k}": v for k, v in ev["mean"].items()})
            score = (ev["mean"]["dice"] + ev["mean"]["cldice"]) / 2
        else:
            score = -rec["loss"]
        hist.append(rec)
        log(json.dumps(rec))
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "epoch": ep + 1, "score": score},
                       os.path.join(out_dir, "best.pt"))
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "epoch": epochs}, os.path.join(out_dir, "last.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    return {"best_score": best, "history": hist}


def load_model(ckpt_path: str, device=None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = build_model(ck["cfg"]["encoder"], None)
    m.load_state_dict(ck["state_dict"])
    dev = device or pick_device()
    return m.to(dev).eval(), ck["cfg"]
