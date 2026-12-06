"""Rohdatenspeicher, Bereinigung, Laden (ohne Netzwerk)."""

from __future__ import annotations

import hashlib
import os
import socket
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from quant.data.clean import build_processed
from quant.data.load import load_prices, wide
from quant.data.store import RawStore

T0 = datetime(2026, 12, 5, 19, 45, 1, tzinfo=UTC)


def make_df(n: int = 30, start: str = "2024-11-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.005, n))
    return pd.DataFrame(
        {
            "date": pd.bdate_range(start, periods=n),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1000, 2000, n).astype(float),
            "dividends": 0.0,
            "stock_splits": 0.0,
        }
    )


UNIVERSE = [{"symbol": "AAA", "group": "g"}, {"symbol": "BBB", "group": "g"}]


def filled_store(tmp_path, clock_times=(T0,)):
    it = iter(clock_times)
    store = RawStore(tmp_path / "data", clock=lambda: next(it))
    return store


def test_write_immutable_and_readonly(tmp_path):
    store = RawStore(tmp_path / "data", clock=lambda: T0)
    e = store.write(make_df(), "yfinance", "AAA", {"start": "x"})
    assert e["path"] == "data/raw/yfinance/AAA/20261205T194501Z.parquet"
    path = tmp_path / e["path"]
    assert (path.stat().st_mode & 0o222) == 0
    with pytest.raises(FileExistsError):
        store.write(make_df(), "yfinance", "AAA", {})
    assert e["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(store.entries()) == 1 and e["n_rows"] == 30


def test_tamper_detected(tmp_path):
    store = RawStore(tmp_path / "data", clock=lambda: T0)
    e = store.write(make_df(), "yfinance", "AAA", {})
    assert store.verify() == []
    path = tmp_path / e["path"]
    os.chmod(path, 0o644)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        store.read(e)
    assert len(store.verify()) == 1


def test_latest_as_of(tmp_path):
    times = [T0, T0 + timedelta(days=1), T0 + timedelta(days=2)]
    it = iter(times)
    store = RawStore(tmp_path / "data", clock=lambda: next(it))
    for _ in times:
        store.write(make_df(), "yfinance", "AAA", {})
    assert store.latest("yfinance", "AAA")["fetched_at_utc"] == "20261207T194501Z"
    got = store.latest("yfinance", "AAA", as_of=T0 + timedelta(days=1, hours=1))
    assert got["fetched_at_utc"] == "20261206T194501Z"
    assert store.latest("yfinance", "AAA", as_of=T0 - timedelta(days=1)) is None
    assert store.latest("yfinance", "ZZZ") is None


def _store_two(tmp_path):
    it = iter([T0, T0 + timedelta(seconds=1)])
    store = RawStore(tmp_path / "data", clock=lambda: next(it))
    dup = pd.concat([make_df(seed=1), make_df(seed=1).iloc[[5]].assign(close=1.0)])
    store.write(dup, "yfinance", "AAA", {})
    store.write(make_df(seed=2), "yfinance", "BBB", {})
    return store


@pytest.fixture
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Netzwerkzugriff im Offline-Test")

    monkeypatch.setattr(socket, "socket", boom)


def test_build_deterministic_offline(tmp_path, no_network):
    store = _store_two(tmp_path)  # kein Downloader beteiligt
    r1 = build_processed(store, UNIVERSE, out_dir=tmp_path / "p1")
    r2 = build_processed(store, UNIVERSE, out_dir=tmp_path / "p2")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert h(r1["prices_path"]) == h(r2["prices_path"])
    assert r1["snapshot_id"] == r2["snapshot_id"]
    assert r1["duplicates_removed"] == {"AAA": 1}
    df = pd.read_parquet(r1["prices_path"])
    assert list(df.columns)[:2] == ["date", "symbol"] and "ret_check" in df.columns
    assert not df.duplicated(["date", "symbol"]).any()
    assert df["symbol"].is_monotonic_increasing
    a = df[df.symbol == "AAA"]
    assert a["ret"].iloc[1] == pytest.approx(a["adj_close"].iloc[1] / a["adj_close"].iloc[0] - 1)
    b = df[df.symbol == "BBB"]
    assert np.allclose(b["ret"].dropna(), b["ret_check"].dropna())


def test_build_as_of(tmp_path):
    store = _store_two(tmp_path)
    r = build_processed(store, UNIVERSE, as_of=T0, out_dir=tmp_path / "p")
    assert r["missing_symbols"] == ["BBB"]


def test_load_prices_holdout(tmp_path):
    store = _store_two(tmp_path)
    r = build_processed(store, UNIVERSE, out_dir=tmp_path / "p")
    full = load_prices(include_holdout=True, path=r["prices_path"], holdout_start="2024-11-20")
    cut = load_prices(path=r["prices_path"], holdout_start="2024-11-20")
    assert full["date"].max() >= pd.Timestamp("2024-11-20")
    assert cut["date"].max() < pd.Timestamp("2024-11-20")
    w = wide("close", cut)
    assert set(w.columns) == {"AAA", "BBB"} and w.index.is_monotonic_increasing


def test_build_drops_bar_of_fetch_day(tmp_path):
    store = RawStore(tmp_path / "data", clock=lambda: T0)  # 2026-12-05 19:45 UTC
    df = make_df(3, start="2026-12-02")  # 2., 3., 4. Dez
    extra = df.iloc[[-1]].assign(date=pd.Timestamp("2026-12-05"))
    store.write(pd.concat([df, extra], ignore_index=True), "yfinance", "AAA", {})
    r = build_processed(store, UNIVERSE, out_dir=tmp_path / "p")
    out = pd.read_parquet(r["prices_path"])
    assert out["date"].max() == pd.Timestamp("2026-12-04") and len(out) == 3
    raw = store.read(store.latest("yfinance", "AAA"))
    assert len(raw) == 4  # Rohdaten unverändert
    assert not list((tmp_path / "p").glob(".*tmp"))


def test_as_of_equals_fetched_at(tmp_path):
    store = RawStore(tmp_path / "data", clock=lambda: T0)
    store.write(make_df(), "yfinance", "AAA", {})
    assert store.latest("yfinance", "AAA", as_of=T0) is not None
    assert store.latest("yfinance", "AAA", as_of=T0 - timedelta(seconds=1)) is None


def test_first_ret_row_nan_per_symbol(tmp_path):
    store = _store_two(tmp_path)
    r = build_processed(store, UNIVERSE, out_dir=tmp_path / "p")
    df = pd.read_parquet(r["prices_path"])
    first = df.groupby("symbol").head(1)
    assert len(first) == 2 and first["ret"].isna().all()
    assert df.groupby("symbol")["ret"].apply(lambda x: x.iloc[1:].notna().all()).all()


def test_write_failure_cleans_tmp_and_no_manifest(tmp_path, monkeypatch):
    store = RawStore(tmp_path / "data", clock=lambda: T0)

    def boom(self, *a, **k):
        raise OSError("disk")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError):
        store.write(make_df(), "yfinance", "AAA", {})
    d = tmp_path / "data" / "raw" / "yfinance" / "AAA"
    assert list(d.iterdir()) == [] and store.entries() == []
