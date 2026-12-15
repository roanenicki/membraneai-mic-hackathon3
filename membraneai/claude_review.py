"""Couche Claude au-dessus du U-Net (défi 1.11).

Deux fonctions :

* ``review_overlays`` : Claude regarde chaque overlay (image + masque prédit)
  avec sa ligne de quantification, et signale les erreurs probables
  (collagène pris pour la lame basale, segments manqués, coupures
  artificielles, bruit). Sortie : ``claude_review.jsonl`` + ``claude_review.csv``.
* ``write_report`` : Claude rédige, à partir de ``quantification.csv`` et de la
  revue, une interprétation biologique prudente pour le résumé de 1 à 2 pages.
  Sortie : ``claude_report.md``.

Crédits : seule la clé fournie par le hackathon est utilisée, lue dans la
variable d'environnement ``MEMBRANEAI_ANTHROPIC_KEY``. Le code ne lit jamais
``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` ni un profil ``ant auth login``,
pour qu'aucun appel ne parte sur un autre compte par erreur.

Par défaut tout tourne en mode simulation (``dry_run=True``) : les requêtes
sont écrites dans ``claude_requests_preview.json`` et aucun appel n'est fait.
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
    "Tu es un expert en microscopie électronique du poumon humain (TEM et SBF-SEM). "
    "On te montre une image et, en surimpression, le masque de lame basale prédit par un U-Net. "
    "La lame basale est une couche fine (environ 50 à 100 nm) et continue sous l'épithélium "
    "alvéolaire et l'endothélium capillaire. Les erreurs typiques sont : fibres de collagène "
    "ou membranes cellulaires prises pour la lame, segments réels manqués, coupures "
    "artificielles d'une lame continue, petits fragments de bruit. "
    "Juge seulement ce que l'image montre. Si l'image ne permet pas de trancher, dis-le. "
    "Réponds en français."
)

REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["ok", "a_verifier", "mauvais"]},
        "confidence": {"type": "string", "enum": ["faible", "moyenne", "haute"]},
        "false_positives": {"type": "string"},
        "missed_segments": {"type": "string"},
        "artificial_gaps": {"type": "string"},
        "quantification_trust": {"type": "string", "enum": ["fiable", "partielle", "non_fiable"]},
        "comment": {"type": "string"},
    },
    "required": [
        "verdict", "confidence", "false_positives", "missed_segments",
        "artificial_gaps", "quantification_trust", "comment",
    ],
    "additionalProperties": False,
}

REPORT_SYSTEM = (
    "Tu aides une équipe de hackathon à rédiger le résumé scientifique (1 à 2 pages) de sa "
    "solution au défi 1.11 : segmentation et quantification de la lame basale dans des images "
    "TEM et SBF-SEM de poumon humain. Tu reçois les mesures automatiques par image et la revue "
    "visuelle de chaque segmentation. Écris en français, en Markdown, avec ces parties : "
    "1) Méthode en bref, 2) Résultats chiffrés (moyennes et dispersion par modalité, en nm et µm), "
    "3) Interprétation biologique prudente (épaisseur, continuité, interruptions, irrégularité, "
    "et ce qu'elles peuvent signifier pour le remodelage de la lame), 4) Limites (images écartées "
    "par la revue, faible nombre d'annotations, biais possibles), 5) Pistes. "
    "N'invente aucun chiffre : n'utilise que ceux fournis. Écarte ou signale les images dont la "
    "revue dit que la quantification n'est pas fiable. Ne donne aucun diagnostic médical."
)


class MissingKeyError(RuntimeError):
    pass


def make_client():
    """Client Anthropic construit uniquement avec la clé du hackathon."""
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise MissingKeyError(
            f"La variable {KEY_ENV} est vide. Mettez-y la clé API fournie par le hackathon "
            "(pas une clé personnelle), puis relancez avec --run."
        )
    import anthropic  # import tardif : le mode simulation n'en a pas besoin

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
    """Corps de la requête Messages pour une image (sans clé, sans appel)."""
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
                    f"Image : {item.image}\n"
                    "Gauche : image brute. Droite : masque prédit en surimpression (si présent).\n"
                    f"Mesures automatiques :\n{_fmt_row(item.quant)}\n\n"
                    "Évalue cette segmentation."
                )},
            ],
        }],
    }


def _parse_json_text(response) -> dict[str, Any]:
    if response.stop_reason == "refusal":
        return {"verdict": "a_verifier", "confidence": "faible", "false_positives": "",
                "missed_segments": "", "artificial_gaps": "",
                "quantification_trust": "partielle", "comment": "Claude a refusé cette image."}
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def _preview(path: Path, requests: Iterable[dict[str, Any]]) -> int:
    """Écrit les requêtes sans les images (trop lourdes) et renvoie leur nombre."""
    out = []
    for r in requests:
        r = json.loads(json.dumps(r))
        for m in r["messages"]:
            if isinstance(m["content"], list):
                for c in m["content"]:
                    if c.get("type") == "image":
                        c["source"]["data"] = f"<png base64, {len(c['source']['data'])} caractères>"
        out.append(r)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return len(out)


def review_overlays(pred_dir: str | Path, dry_run: bool = True, effort: str = "medium",
                    limit: int | None = None, client=None) -> Path:
    pred_dir = Path(pred_dir)
    items = collect_items(pred_dir)[:limit] if limit else collect_items(pred_dir)
    if not items:
        raise FileNotFoundError(f"Aucun overlay trouvé dans {pred_dir}/overlays avec quantification.csv")
    if dry_run:
        n = _preview(pred_dir / "claude_requests_preview.json",
                     (review_request(i, effort) for i in items))
        print(f"[simulation] {n} requêtes de revue préparées, aucun appel, aucun crédit utilisé.")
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
    review = rev_path.read_text() if rev_path.exists() else "(pas de revue disponible)"
    val_path = pred_dir.parent / "val_scores.csv"
    val = val_path.read_text() if val_path.exists() else "(scores de validation absents)"
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": REPORT_SYSTEM,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": (
            f"Scores de validation (Dice, IoU, clDice, comparés à la référence Sato) :\n{val}\n\n"
            f"Mesures par image (quantification.csv) :\n{quant}\n\n"
            f"Revue visuelle par image (claude_review.csv) :\n{review}\n\n"
            "Rédige le résumé."
        )}],
    }


def write_report(pred_dir: str | Path, dry_run: bool = True, effort: str = "high",
                 client=None) -> Path:
    pred_dir = Path(pred_dir)
    req = report_request(pred_dir, effort)
    if dry_run:
        out = pred_dir / "claude_report_request_preview.json"
        _preview(out, [req])
        print("[simulation] requête du rapport préparée, aucun appel, aucun crédit utilisé.")
        return out
    client = client or make_client()
    resp = client.beta.messages.create(**req)
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude a refusé de rédiger le rapport.")
    text = "\n".join(b.text for b in resp.content if b.type == "text")
    out = pred_dir / "claude_report.md"
    out.write_text(text)
    print(f"Rapport écrit : {out}")
    return out
