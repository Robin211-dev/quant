"""Append-only Registry der Regeln (experiments/rules.jsonl). Kein Ändern, kein Löschen."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from quant.rules.spec import RuleError, RuleSpec

DEFAULT_PATH = Path("experiments/rules.jsonl")


def _read(path: Path | str | None) -> list[dict]:
    p = Path(path) if path is not None else DEFAULT_PATH
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def list_rules(path: Path | str | None = None) -> list[dict]:
    """Alle Einträge (alle Versionen) in Registrierungsreihenfolge."""
    return _read(path)


def get(name: str, version: int | None = None, path: Path | str | None = None) -> dict:
    recs = [r for r in _read(path) if r["name"] == name]
    if not recs:
        raise RuleError(f"Regel nicht gefunden: {name}")
    if version is None:
        return max(recs, key=lambda r: r["version"])
    for r in recs:
        if r["version"] == int(version):
            return r
    raise RuleError(f"Regel {name} hat keine Version {version}")


def _default_snapshot() -> str:
    try:
        from quant.reporting.common import snapshot_id

        return snapshot_id()
    except (OSError, KeyError, ValueError):
        return "unknown"


def register(
    spec: RuleSpec, path: Path | str | None = None, data_snapshot: str | None = None
) -> dict:
    """Registriert die Regel. Gleicher Name + gleicher Hash wie die neueste Version → bestehender
    Eintrag (nichts geschrieben). Gleicher Name, anderer Hash → version + 1."""
    p = Path(path) if path is not None else DEFAULT_PATH
    recs = [r for r in _read(p) if r["name"] == spec.name]
    latest = max(recs, key=lambda r: r["version"]) if recs else None
    if latest is not None and latest["spec_hash"] == spec.spec_hash:
        return latest
    rec = {
        "name": spec.name,
        "version": (latest["version"] + 1) if latest else 1,
        "spec": spec.to_dict(),
        "spec_hash": spec.spec_hash,
        "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_snapshot": data_snapshot if data_snapshot is not None else _default_snapshot(),
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return rec


def spec_of(entry: dict) -> RuleSpec:
    return RuleSpec.from_dict(entry["spec"])
