"""Konfiguration laden (config/*.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Verzeichnis mit pyproject.toml, ausgehend von dieser Datei."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("pyproject.toml nicht gefunden")


def _load_yaml(name: str) -> dict[str, Any]:
    with (project_root() / "config" / name).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_settings() -> dict[str, Any]:
    return _load_yaml("settings.yaml")


def load_costs() -> dict[str, Any]:
    return _load_yaml("costs.yaml")


def _load_universe_raw() -> dict[str, Any]:
    return _load_yaml("universe.yaml")


def universe_start() -> str:
    return str(_load_universe_raw()["start"])


def load_universe() -> list[dict[str, str]]:
    """Liste von dicts: symbol, name, group, survivorship, cost_profile, calendar, currency.
    Enthält NUR handelbare Titel (keine Hilfsreihen, siehe load_auxiliary)."""
    raw = _load_universe_raw()
    out: list[dict[str, str]] = []
    for group, spec in raw["groups"].items():
        for symbol, name in spec["symbols"].items():
            out.append(
                {
                    "symbol": str(symbol),
                    "name": str(name),
                    "group": str(group),
                    "survivorship": str(spec["survivorship"]),
                    "cost_profile": str(spec["cost_profile"]),
                    "calendar": str(spec["calendar"]),
                    "currency": str(spec.get("currency", "USD")),
                }
            )
    return out


def load_auxiliary() -> dict[str, str]:
    """Hilfsreihen (Symbol → Beschreibung): nicht handelbar, nicht in Forschungs-Panels."""
    return {str(k): str(v) for k, v in (_load_universe_raw().get("auxiliary") or {}).items()}
