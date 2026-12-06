"""Regelspezifikation (unveränderlich, mit stabilem Hash)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

CRITERIA = ("vol_forecast_low", "sharpe_3y", "mom_12_1", "ret_1y", "vol_1y_low", "cost_low")
WEIGHTINGS = ("equal", "inverse_vol")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
DEFAULT_GROUPS = ("us_etf", "xetra_etf")


class RuleError(ValueError):
    """Ungültige Regel oder Registry-Operation."""


def _int(x, label: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise RuleError(f"{label} muss eine ganze Zahl >= 1 sein (erhalten: {x!r})")
    if x < 1:
        raise RuleError(f"{label} muss >= 1 sein (erhalten: {x})")
    return x


@dataclass(frozen=True)
class RuleSpec:
    name: str
    criterion: str
    top_n: int
    rebalance_days: int
    description: str = ""
    groups: tuple[str, ...] = field(default=DEFAULT_GROUPS)
    symbols: tuple[str, ...] | None = None
    exclude_high_survivorship: bool = True
    weighting: str = "equal"
    trend_filter: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not NAME_RE.match(self.name):
            raise RuleError(f"Ungültiger Regelname {self.name!r} (erlaubt: {NAME_RE.pattern})")
        if self.criterion not in CRITERIA:
            raise RuleError(f"Unbekanntes Kriterium {self.criterion!r} (erlaubt: {CRITERIA})")
        if self.weighting not in WEIGHTINGS:
            raise RuleError(f"Unbekannte Gewichtung {self.weighting!r} (erlaubt: {WEIGHTINGS})")
        _int(self.top_n, "top_n")
        _int(self.rebalance_days, "rebalance_days")
        for flag in ("exclude_high_survivorship", "trend_filter"):
            if not isinstance(getattr(self, flag), bool):
                raise RuleError(f"{flag} muss bool sein")
        groups = tuple(str(g) for g in (self.groups or ()))
        symbols = None if self.symbols is None else tuple(str(s) for s in self.symbols)
        if symbols is not None and not symbols:
            raise RuleError("symbols darf nicht leer sein (None für 'nach Gruppen')")
        if symbols is None and not groups:
            raise RuleError("Entweder groups oder symbols angeben")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "symbols", symbols)

    def canonical(self) -> dict:
        """Inhaltliche Festlegung ohne Metadaten (Name, Beschreibung). Basis des Hashs."""
        return {
            "criterion": self.criterion,
            "exclude_high_survivorship": self.exclude_high_survivorship,
            "groups": sorted(self.groups),
            "rebalance_days": self.rebalance_days,
            "symbols": None if self.symbols is None else sorted(self.symbols),
            "top_n": self.top_n,
            "trend_filter": self.trend_filter,
            "weighting": self.weighting,
        }

    @property
    def spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical(), sort_keys=True).encode()).hexdigest()

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, **self.canonical()}

    @classmethod
    def from_dict(cls, d: dict) -> RuleSpec:
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            groups=tuple(d.get("groups") or ()),
            symbols=None if d.get("symbols") is None else tuple(d["symbols"]),
            exclude_high_survivorship=d["exclude_high_survivorship"],
            criterion=d["criterion"],
            top_n=d["top_n"],
            rebalance_days=d["rebalance_days"],
            weighting=d["weighting"],
            trend_filter=d["trend_filter"],
        )
