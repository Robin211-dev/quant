"""Deterministische Bereinigung: Rohsnapshots -> processed/prices.parquet."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant.config import load_settings, project_root
from quant.data.store import RawStore, _parse_ts

SOURCE = "yfinance"
COLS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "ret",
    "ret_check",
]
_SCHEMA = pa.schema(
    [
        ("date", pa.timestamp("ns")),
        ("symbol", pa.string()),
        *[(c, pa.float64()) for c in COLS[2:]],
    ]
)


def default_processed_dir() -> Path:
    return project_root() / load_settings()["data_dir"] / "processed"


def _prepare(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    n_before = len(df)
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date")
    n_dup = n_before - len(df)
    df["symbol"] = symbol
    df = df.reset_index(drop=True)
    for c in COLS[2:10]:
        df[c] = df[c].astype("float64")
    df["ret"] = df["adj_close"].pct_change(fill_method=None)
    df["ret_check"] = (df["close"] + df["dividends"]) / df["close"].shift(1) - 1
    return df[COLS], n_dup


def build_processed(
    store: RawStore,
    universe: list[dict],
    as_of: datetime | None = None,
    out_dir: Path | None = None,
) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else default_processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, used, dups, missing = [], [], {}, []
    for symbol in sorted(u["symbol"] for u in universe):
        entry = store.latest(SOURCE, symbol, as_of)
        if entry is None:
            missing.append(symbol)
            continue
        frame, n_dup = _prepare(store.read(entry), symbol)
        # Tagesbalken ab dem Abrufdatum (UTC) können unvollständig sein -> verwerfen
        cutoff = pd.Timestamp(_parse_ts(entry["fetched_at_utc"]).date())
        frame = frame[frame["date"] < cutoff].reset_index(drop=True)
        frames.append(frame)
        used.append(entry)
        if n_dup:
            dups[symbol] = n_dup
    if not frames:
        raise RuntimeError("Keine Rohdaten für das Universum vorhanden")
    prices = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"], kind="stable")
    prices = prices.reset_index(drop=True)

    table = pa.Table.from_pandas(prices, schema=_SCHEMA, preserve_index=False)
    table = table.replace_schema_metadata(None)
    prices_path = out_dir / "prices.parquet"
    tmp_prices = out_dir / ".prices.parquet.tmp"
    pq.write_table(table, tmp_prices, compression="zstd", use_dictionary=False)
    os.replace(tmp_prices, prices_path)

    snapshot_id = hashlib.sha256(
        json.dumps(sorted(e["sha256"] for e in used)).encode()
        + json.dumps(used, sort_keys=True).encode()
    ).hexdigest()
    snap = {
        "snapshot_id": snapshot_id,
        "as_of": None if as_of is None else as_of.isoformat(),
        "entries": used,
        "missing_symbols": missing,
        "duplicates_removed": dups,
        "n_rows": len(prices),
    }
    snap_path = out_dir / "snapshot.json"
    tmp_snap = out_dir / ".snapshot.json.tmp"
    tmp_snap.write_text(json.dumps(snap, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_snap, snap_path)
    return {
        "snapshot_id": snapshot_id,
        "prices_path": prices_path,
        "snapshot_path": snap_path,
        "duplicates_removed": dups,
        "missing_symbols": missing,
    }


def build_aux(
    store: RawStore,
    aux_symbols: list[str],
    as_of: datetime | None = None,
    out_dir: Path | None = None,
) -> dict | None:
    """Hilfsreihen (date, symbol, close) -> aux.parquet + aux.json (eigene aux_snapshot_id).

    Berührt prices.parquet und snapshot.json nicht. Ohne Rohdaten: None.
    """
    out_dir = Path(out_dir) if out_dir is not None else default_processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, used, missing = [], [], []
    for symbol in sorted(aux_symbols):
        entry = store.latest(SOURCE, symbol, as_of)
        if entry is None:
            missing.append(symbol)
            continue
        raw = store.read(entry)
        df = raw[["date", "close"]].copy()
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        df = df.drop_duplicates(subset="date", keep="last").sort_values("date")
        cutoff = pd.Timestamp(_parse_ts(entry["fetched_at_utc"]).date())
        df = df[df["date"] < cutoff]
        df["symbol"] = symbol
        df["close"] = df["close"].astype("float64")
        frames.append(df[["date", "symbol", "close"]])
        used.append(entry)
    if not frames:
        return None
    aux = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"], kind="stable")
    aux = aux.reset_index(drop=True)
    schema = pa.schema(
        [("date", pa.timestamp("ns")), ("symbol", pa.string()), ("close", pa.float64())]
    )
    table = pa.Table.from_pandas(aux, schema=schema, preserve_index=False)
    table = table.replace_schema_metadata(None)
    path = out_dir / "aux.parquet"
    tmp = out_dir / ".aux.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd", use_dictionary=False)
    os.replace(tmp, path)
    aux_id = hashlib.sha256(
        json.dumps(sorted(e["sha256"] for e in used)).encode()
        + json.dumps(used, sort_keys=True).encode()
    ).hexdigest()
    meta = {
        "aux_snapshot_id": aux_id,
        "as_of": None if as_of is None else as_of.isoformat(),
        "entries": used,
        "missing_symbols": missing,
        "n_rows": len(aux),
    }
    tmp_j = out_dir / ".aux.json.tmp"
    tmp_j.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_dir / "aux.json")
    return {"aux_snapshot_id": aux_id, "aux_path": path, "missing_symbols": missing}
