"""Claude layer on top of the U-Net (challenge 1.11).

Two functions:

* ``review_overlays``: Claude looks at each overlay (image + predicted mask)
  with its quantification row and flags likely errors (collagen taken for
  the basal lamina, missed segments, artificial gaps, noise).
  Output: ``claude_review.jsonl`` + ``claude_review.csv``.
* ``write_report``: from ``quantification.csv`` and the review, Claude writes
  a cautious biological interpretation for the 1-2 page summary.
  Output: ``claude_report.md``.

Credits: only the key provided by the hackathon is used, read from the
``MEMBRANEAI_ANTHROPIC_KEY`` environment variable. The code never reads
``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an ``ant auth login`` profile,
so that no call goes to another account by mistake.

By default everything runs as a dry run (``dry_run=True``): the requests are
written to ``claude_requests_preview.json`` and no call is made.
"""
from __future__ import annotations

import base64
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

KEY_ENV = "MEMBRANEAI_ANTHROPIC_KEY"
MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

REVIEW_SYSTEM = (
    "You are an expert in electron microscopy of the human lung (TEM and SBF-SEM). "
    "You are shown an image and, overlaid, the basal lamina mask predicted by a U-Net. "
    "The basal lamina is a thin (about 50-100 nm), continuous layer under the alveolar "
    "epithelium and the capillary endothelium. Typical errors are: collagen fibres or cell "
    "membranes taken for the lamina, real segments missed, artificial breaks in a continuous "
    "lamina, small noise fragments. "
    "Judge only what the image shows. If the image does not allow a decision, say so. "
    "Answer in English."
)

REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["ok", "to_check", "poor"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "false_positives": {"type": "string"},
        "missed_segments": {"type": "string"},
        "artificial_gaps": {"type": "string"},
        "quantification_trust": {"type": "string", "enum": ["reliable", "partial", "not_reliable"]},
        "comment": {"type": "string"},
    },
    "required": [
        "verdict", "confidence", "false_positives", "missed_segments",
        "artificial_gaps", "quantification_trust", "comment",
    ],
    "additionalProperties": False,
}

REPORT_SYSTEM = (
    "You help a hackathon team write the scientific summary (1-2 pages) of its solution to "
    "challenge 1.11: segmentation and quantification of the basal lamina in TEM and SBF-SEM "
    "images of human lung. You receive the automatic per-image measurements and the visual "
    "review of each segmentation. Write in English, in Markdown, with these parts: "
    "1) Method in brief, 2) Quantitative results (means and spread per modality, in nm and um), "
    "3) Cautious biological interpretation (thickness, continuity, interruptions, irregularity, "
    "and what they may mean for lamina remodelling), 4) Limitations (images excluded by the "
    "review, few annotations, possible biases), 5) Next steps. "
    "Do not invent any number: use only those provided. Exclude or flag the images whose "
    "review says the quantification is not reliable. Give no medical diagnosis."
)


class MissingKeyError(RuntimeError):
    pass


def make_client():
    """Anthropic client built only from the hackathon key."""
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise MissingKeyError(
            f"{KEY_ENV} is empty. Put the API key provided by the hackathon in it "
            "(not a personal key), then run again with --run."
        )
    import anthropic  # late import: the dry run does not need it

    return anthropic.Anthropic(api_key=key)


def _b64_png(path: Path) -> str:
    return base64.standard_b64encode(path.read_bytes()).decode("utf-8")


def _read_quant(quant_csv: Path) -> dict[str, dict[str, str]]:
    with open(quant_csv, newline="") as f:
        return {row["image"]: row for row in csv.DictReader(f)}


def _fmt_row(row: dict[str, str]) -> str:
    return "\n".join(f"- {k} : {v}" for k, v in row.items())


@dataclass
class ReviewItem:
    image: str
    overlay: Path
    quant: dict[str, str]


def collect_items(pred_dir: Path) -> list[ReviewItem]:
    quant = _read_quant(pred_dir / "quantification.csv")
    items = []
    for name, row in sorted(quant.items()):
        ov = pred_dir / "overlays" / f"{name}.png"
        if ov.exists():
            items.append(ReviewItem(name, ov, row))
    return items


def review_request(item: ReviewItem, effort: str = "medium") -> dict[str, Any]:
    """Messages request body for one image (no key, no call)."""
    return {
        "model": MODEL,
        "max_tokens": 4000,
        "system": REVIEW_SYSTEM,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": REVIEW_SCHEMA},
        },
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": _b64_png(item.overlay)}},
                {"type": "text", "text": (
                    f"Image: {item.image}\n"
                    "Left: raw image. Right: predicted mask overlaid (if any).\n"
                    f"Automatic measurements:\n{_fmt_row(item.quant)}\n\n"
                    "Assess this segmentation."
                )},
            ],
        }],
    }


def _parse_json_text(response) -> dict[str, Any]:
    if response.stop_reason == "refusal":
        return {"verdict": "to_check", "confidence": "low", "false_positives": "",
                "missed_segments": "", "artificial_gaps": "",
                "quantification_trust": "partial", "comment": "Claude declined this image."}
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def _preview(path: Path, requests: Iterable[dict[str, Any]]) -> int:
    """Write the requests without the images (too large) and return how many there are."""
    out = []
    for r in requests:
        r = json.loads(json.dumps(r))
        for m in r["messages"]:
            if isinstance(m["content"], list):
                for c in m["content"]:
                    if c.get("type") == "image":
                        c["source"]["data"] = f"<png base64, {len(c['source']['data'])} characters>"
        out.append(r)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return len(out)


def review_overlays(pred_dir: str | Path, dry_run: bool = True, effort: str = "medium",
                    limit: int | None = None, client=None) -> Path:
    pred_dir = Path(pred_dir)
    items = collect_items(pred_dir)[:limit] if limit else collect_items(pred_dir)
    if not items:
        raise FileNotFoundError(f"No overlay found in {pred_dir}/overlays with quantification.csv")
    if dry_run:
        n = _preview(pred_dir / "claude_requests_preview.json",
                     (review_request(i, effort) for i in items))
        print(f"[dry run] {n} review requests prepared, no call made, no credit used.")
        return pred_dir / "claude_requests_preview.json"

    client = client or make_client()
    jsonl = pred_dir / "claude_review.jsonl"
    rows = []
    with open(jsonl, "w") as f:
        for it in items:
            resp = client.beta.messages.create(**review_request(it, effort))
            data = {"image": it.image, **_parse_json_text(resp), "model": getattr(resp, "model", MODEL)}
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            rows.append(data)
            print(f"{it.image}: {data['verdict']} ({data['quantification_trust']})")
    with open(pred_dir / "claude_review.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return jsonl


def report_request(pred_dir: Path, effort: str = "high") -> dict[str, Any]:
    quant = (pred_dir / "quantification.csv").read_text()
    rev_path = pred_dir / "claude_review.csv"
    review = rev_path.read_text() if rev_path.exists() else "(no review available)"
    val_path = pred_dir.parent / "val_scores.csv"
    val = val_path.read_text() if val_path.exists() else "(no validation scores)"
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": REPORT_SYSTEM,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": (
            f"Validation scores (Dice, IoU, clDice, against the Sato baseline):\n{val}\n\n"
            f"Per-image measurements (quantification.csv):\n{quant}\n\n"
            f"Per-image visual review (claude_review.csv):\n{review}\n\n"
            "Write the summary."
        )}],
    }


def write_report(pred_dir: str | Path, dry_run: bool = True, effort: str = "high",
                 client=None) -> Path:
    pred_dir = Path(pred_dir)
    req = report_request(pred_dir, effort)
    if dry_run:
        out = pred_dir / "claude_report_request_preview.json"
        _preview(out, [req])
        print("[dry run] report request prepared, no call made, no credit used.")
        return out
    client = client or make_client()
    resp = client.beta.messages.create(**req)
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined to write the report.")
    text = "\n".join(b.text for b in resp.content if b.type == "text")
    out = pred_dir / "claude_report.md"
    out.write_text(text)
    print(f"Report written: {out}")
    return out
