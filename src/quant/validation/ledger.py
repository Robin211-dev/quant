"""Append-only Experiment-Ledger (Versuchszähler für DSR/PBO).

Jede Auswertung einer Strategie- oder Modellvariante wird als eine JSON-Zeile in
``experiments/ledger.jsonl`` angehängt – auch schlechte und verworfene Varianten.
Eine *Familie* bündelt Varianten, die als Alternativen zueinander gelten (aus denen
also „die beste" gewählt werden könnte); DSR verwendet N und Var(SR) der Familie.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path("experiments/ledger.jsonl")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@dataclass
class Ledger:
    path: Path = DEFAULT_PATH

    def __post_init__(self):
        self.path = Path(self.path)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open() as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def next_id(self) -> str:
        return f"EXP-{len(self.records()) + 1:04d}"

    def log(
        self,
        family: str,
        name: str,
        params: dict,
        metrics: dict,
        data_snapshot: str,
        notes: str = "",
    ) -> dict:
        """Hängt einen Versuch an. metrics muss die Schlüssel 'sr_period' (darf None sein,
        z. B. bei Volatilitätsprognosen) und 'n_obs' enthalten.

        Ein identischer Versuch (family, name, params, data_snapshot) wird nicht erneut
        gezählt: Das erneute Ausführen desselben Berichts ist kein neuer Versuch. Wer
        Strategie-Code ändert, muss deshalb einen Parameter wie 'version' erhöhen.
        """
        for key in ("sr_period", "n_obs"):
            if key not in metrics:
                raise ValueError(f"metrics braucht '{key}' (für DSR)")
        key = _trial_key(family, name, params, data_snapshot)
        for existing in self.records():
            if (
                _trial_key(
                    existing["family"],
                    existing["name"],
                    existing["params"],
                    existing["data_snapshot"],
                )
                == key
            ):
                return existing
        rec = {
            "id": self.next_id(),
            "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "family": family,
            "name": name,
            "params": params,
            "metrics": {k: _jsonable(v) for k, v in metrics.items()},
            "data_snapshot": data_snapshot,
            "git_commit": _git_commit(),
            "notes": notes,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def family_stats(self, family: str, data_snapshot: str | None = None) -> dict[str, float]:
        """N = alle Versuche der Familie (auch solche ohne gültige SR, z. B. nie
        investiert – sie waren trotzdem Versuche). Var(SR) über die gültigen SR.

        data_snapshot: nur Versuche auf diesem Datenstand. Dieselbe Variante auf einem
        neueren Datenstand ist keine neue Auswahl und darf N nicht verdoppeln; neue
        Varianten erscheinen dagegen mit dem neuen Datenstand im Ledger.
        """
        recs = [
            r
            for r in self.records()
            if r["family"] == family
            and (data_snapshot is None or r["data_snapshot"] == data_snapshot)
        ]
        srs = [r["metrics"].get("sr_period") for r in recs]
        srs = [s for s in srs if s is not None and np.isfinite(s)]
        return {
            "n_trials": len(recs),
            "sr_variance": float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0,
        }


def _trial_key(family, name, params, data_snapshot) -> str:
    return json.dumps([family, name, params, data_snapshot], sort_keys=True, default=str)


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v
