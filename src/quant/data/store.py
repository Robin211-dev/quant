"""Unveränderlicher Rohdatenspeicher mit Manifest und SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quant.config import load_settings, project_root

_TS_FMT = "%Y%m%dT%H%M%SZ"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


def _parse_ts(s: str) -> datetime:
    return datetime.strptime(s, _TS_FMT).replace(tzinfo=UTC)


def _versions() -> dict[str, str]:
    import pyarrow
    import yfinance

    return {
        "yfinance": yfinance.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
    }


class RawStore:
    def __init__(self, root: Path | None = None, clock: Callable[[], datetime] = _utcnow) -> None:
        self.root = Path(root) if root is not None else project_root() / load_settings()["data_dir"]
        self.clock = clock
        self.manifest_path = self.root / "manifest.jsonl"

    # -- schreiben -----------------------------------------------------------------
    def write(self, df: pd.DataFrame, source: str, symbol: str, params: dict[str, Any]) -> dict:
        fetched = self.clock().astimezone(UTC)
        ts = fetched.strftime(_TS_FMT)
        path = self.root / "raw" / source / _safe(symbol) / f"{ts}.parquet"
        if path.exists():
            raise FileExistsError(f"Rohdatei existiert bereits (wird nie überschrieben): {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.tmp"
        try:
            with tmp.open("wb") as fh:
                df.to_parquet(fh, index=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o444)
            os.link(tmp, path)  # schlägt mit FileExistsError fehl, wenn Ziel existiert
        finally:
            tmp.unlink(missing_ok=True)
        dates = pd.to_datetime(df["date"]) if "date" in df.columns and len(df) else None
        entry = {
            "source": source,
            "symbol": symbol,
            "path": path.relative_to(self.root.parent).as_posix(),
            "fetched_at_utc": ts,
            "params": params,
            "sha256": sha256_file(path),
            "n_rows": len(df),
            "first_date": None if dates is None else dates.min().strftime("%Y-%m-%d"),
            "last_date": None if dates is None else dates.max().strftime("%Y-%m-%d"),
            "versions": _versions(),
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    # -- lesen ---------------------------------------------------------------------
    def entries(self, source: str | None = None, symbol: str | None = None) -> list[dict]:
        if not self.manifest_path.exists():
            return []
        out = []
        with self.manifest_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                e = json.loads(line)
                if (source is None or e["source"] == source) and (
                    symbol is None or e["symbol"] == symbol
                ):
                    out.append(e)
        return out

    def latest(self, source: str, symbol: str, as_of: datetime | None = None) -> dict | None:
        cands = self.entries(source, symbol)
        if as_of is not None:
            if as_of.tzinfo is None:
                as_of = as_of.replace(tzinfo=UTC)
            cands = [e for e in cands if _parse_ts(e["fetched_at_utc"]) <= as_of]
        if not cands:
            return None
        return max(cands, key=lambda e: e["fetched_at_utc"])

    def _abs(self, entry: dict) -> Path:
        return self.root.parent / entry["path"]

    def read(self, entry: dict) -> pd.DataFrame:
        path = self._abs(entry)
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256-Abweichung bei {path}: {actual} != {entry['sha256']}")
        return pd.read_parquet(path)

    def verify(self) -> list[dict]:
        problems = []
        for e in self.entries():
            path = self._abs(e)
            if not path.exists():
                problems.append({"path": e["path"], "problem": "Datei fehlt"})
            elif sha256_file(path) != e["sha256"]:
                problems.append({"path": e["path"], "problem": "SHA-256 abweichend"})
        return problems
