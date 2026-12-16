"""Command line:
  python -m membraneai.cli check   --data DATA [--masks MASKS] [--crops CROPS] --out runs/check
  python -m membraneai.cli train   --data DATA [--masks ...] --out runs/unet1 [--epochs 30]
  python -m membraneai.cli predict --data DATA --ckpt runs/unet1/best.pt --out runs/unet1/pred
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def _common(p):
    p.add_argument("--data", required=True, help="folder with the NOMAD TIF files (searched recursively)")
    p.add_argument("--masks", default=None, help="team masks: full-size PNG named like the raw image")
    p.add_argument("--crops", default=None, help="crop pairs <name>_img.png / <name>_mask.png")
    p.add_argument("--no-organizer", action="store_true", help="ignore *_Basallamina.tif annotations")
    p.add_argument("--line-width-nm", type=float, default=None,
                   help="if annotations are thin drawn lines, turn them into a band this wide (nm)")
    p.add_argument("--out", required=True)


def _load(a):
    from .data import load_samples
    return load_samples(a.data, a.masks, a.crops, not a.no_organizer, a.line_width_nm)


def cmd_check(a):
    from .data import save_mask_preview
    from .metrics import quantify
    os.makedirs(a.out, exist_ok=True)
    lab, unl = _load(a)
    save_mask_preview(lab, os.path.join(a.out, "mask_preview.png"), max_n=12)
    rows = [{"name": s.name, "source": s.source, "px_nm": s.px_nm, "shape": s.image.shape,
             "mask_pct": 100 * s.mask.mean(), **quantify(s.mask, s.px_nm)} for s in lab]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "ground_truth_quantification.csv"), index=False)
    print(df.to_string())
    print("Check", os.path.join(a.out, "mask_preview.png"), "before training.")


def cmd_train(a):
    from .data import split_by_image
    from .engine import evaluate, load_model, train
    lab, _ = _load(a)
    if not lab:
        raise SystemExit("No labelled images found")
    tr, va = split_by_image(lab, a.val_frac, a.seed, a.val_names.split(",") if a.val_names else None)
    print("train:", [s.name for s in tr]); print("val:", [s.name for s in va])
    weights = None if a.weights in ("none", "None", "") else a.weights
    res = train(tr, va, a.out, a.encoder, weights, a.target_nm, a.tile, a.epochs, a.steps, a.batch,
                a.lr, a.alpha, a.warmup, a.workers, a.seed)
    if va:
        model, cfg = load_model(os.path.join(a.out, "best.pt"))
        ev = evaluate(model, va, cfg["target_nm"], cfg["tile"], tta=True, with_baseline=True)
        pd.DataFrame(ev["per_image"]).to_csv(os.path.join(a.out, "val_scores.csv"), index=False)
        print("VAL (best checkpoint, TTA):", json.dumps(ev["mean"], indent=1))
    print("best score", res["best_score"])


def cmd_predict(a):
    from skimage import io as skio
    from skimage import morphology
    from .data import find_images, modality, pixel_nm, read_gray
    from .engine import load_model, predict_prob
    from .metrics import quantify, _rso
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    model, cfg = load_model(a.ckpt)
    raw, _ = find_images(a.data)
    rows = []
    for i, f in enumerate(raw):
        img = read_gray(f); px = pixel_nm(f)
        prob = predict_prob(model, img, px, cfg["target_nm"], cfg["tile"], tta=not a.no_tta)
        m = _rso(prob > a.thr, int(a.min_area_nm2 / px ** 2))
        stem = os.path.splitext(os.path.basename(f))[0]
        skio.imsave(os.path.join(a.out, "masks", stem + "_mask.png"), (m * 255).astype(np.uint8), check_contrast=False)
        # left: raw image; right: predicted mask overlaid (read by the Claude review)
        fig, axs = plt.subplots(1, 2, figsize=(16, 8))
        axs[0].imshow(img, cmap="gray")
        axs[1].imshow(img, cmap="gray"); axs[1].imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.5)
        for ax in axs: ax.axis("off")
        fig.savefig(os.path.join(a.out, "overlays", stem + ".png"), dpi=72, bbox_inches="tight"); plt.close(fig)
        rows.append({"image": stem, "modality": modality(f), "px_nm": px, **quantify(m, px)})
        print(f"[{i + 1}/{len(raw)}] {stem}", {k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items() if k.startswith(("thick", "n_", "total"))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "quantification.csv"), index=False)
    print(df.groupby("modality")[["thickness_mean_nm", "irregularity_cv", "continuity_index", "interruptions_per_10um"]].describe().T)


def cmd_requantify(a):
    """Recompute quantification.csv from saved masks with each file's own pixel size."""
    from .data import find_images, modality, pixel_nm, read_gray
    from .metrics import quantify
    raw, _ = find_images(a.data)
    by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in raw}
    qpath = os.path.join(a.pred, "quantification.csv")
    if os.path.exists(qpath) and not os.path.exists(qpath.replace(".csv", "_fixed_px.csv")):
        os.replace(qpath, qpath.replace(".csv", "_fixed_px.csv"))  # keep the old values
    rows = []
    for mp in sorted(glob.glob(os.path.join(a.pred, "masks", "*_mask.png"))):
        stem = os.path.basename(mp)[:-len("_mask.png")]
        f = by_stem.get(stem)
        if f is None:
            continue
        m = read_gray(mp) > 0.5
        px = pixel_nm(f)
        rows.append({"image": stem, "modality": modality(f), "px_nm": round(px, 4), **quantify(m, px)})
    df = pd.DataFrame(rows)
    df.to_csv(qpath, index=False)
    print(df[["image", "px_nm", "total_length_um", "thickness_mean_nm", "continuity_index"]].round(3).to_string(index=False))
    print(f"{len(df)} images requantified -> {qpath}")


def cmd_review(a):
    from .claude_review import review_overlays, write_report
    dry = not a.run
    review_overlays(a.pred, dry_run=dry, effort=a.effort, limit=a.limit)
    if not a.no_report:
        write_report(a.pred, dry_run=dry)


def main(argv=None):
    ap = argparse.ArgumentParser("membraneai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); _common(c); c.set_defaults(fn=cmd_check)
    t = sub.add_parser("train"); _common(t); t.set_defaults(fn=cmd_train)
    t.add_argument("--encoder", default="efficientnet-b3")
    t.add_argument("--weights", default="imagenet", help="'imagenet' or 'none'")
    t.add_argument("--target-nm", type=float, default=14.0, help="common pixel size for both modalities")
    t.add_argument("--tile", type=int, default=512)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--steps", type=int, default=100, help="batches per epoch")
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--alpha", type=float, default=0.3, help="weight of the clDice term")
    t.add_argument("--warmup", type=int, default=3, help="epochs without clDice")
    t.add_argument("--val-frac", type=float, default=0.25)
    t.add_argument("--val-names", default=None, help="comma-separated image names for validation")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("predict"); p.set_defaults(fn=cmd_predict)
    p.add_argument("--data", required=True); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--min-area-nm2", type=float, default=2e5)
    p.add_argument("--no-tta", action="store_true")
    q = sub.add_parser("requantify", help="recompute measurements from saved masks with per-file pixel sizes")
    q.add_argument("--data", required=True); q.add_argument("--pred", required=True); q.set_defaults(fn=cmd_requantify)
    r = sub.add_parser("review", help="overlay review and report by Claude (dry run by default)")
    r.set_defaults(fn=cmd_review)
    r.add_argument("--pred", required=True, help="dossier de sortie de 'predict'")
    r.add_argument("--run", action="store_true",
                   help="really make the calls (uses the credits of the MEMBRANEAI_ANTHROPIC_KEY key)")
    r.add_argument("--limit", type=int, default=None, help="review only the first N images")
    r.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--no-report", action="store_true", help="review only, no report")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
