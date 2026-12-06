"""Gemeinsame Helfer für Markdown-Berichte."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quant.data.clean import default_processed_dir
from quant.validation.ledger import _git_commit

PLACEHOLDER = "<!-- EINORDNUNG -->"


def git_commit() -> str:
    return _git_commit()


def snapshot_id() -> str:
    path = default_processed_dir() / "snapshot.json"
    return str(json.loads(Path(path).read_text(encoding="utf-8"))["snapshot_id"])


def fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x * 100:.{nd}f} %" if pct else f"{x:.{nd}f}"


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(r) + " |" for r in rows],
        "",
    ]


def interpretation(path, snap_id: str) -> str:
    """Menschliche Einordnung (versioniert, gilt für einen bestimmten Datenstand).

    Die Datei beginnt mit einer Zeile `snapshot: <id>`. Passt sie nicht zum aktuellen
    Datenstand, wird die Einordnung mit einem deutlichen Hinweis versehen. Fehlt die
    Datei, steht ein Platzhalter im Bericht.
    """
    path = Path(path)
    if not path.exists():
        return PLACEHOLDER
    first, _, body = path.read_text().partition("\n")
    snap = first.removeprefix("snapshot:").strip()
    if snap != snap_id:
        return (
            f"> **Achtung:** Diese Einordnung wurde für Snapshot `{snap[:12]}…` geschrieben, "
            f"der Bericht nutzt `{snap_id[:12]}…`. Zahlen können abweichen.\n\n" + body
        )
    return body
