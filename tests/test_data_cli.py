"""CLI: fetch (Downloader ersetzt), Cache, Fehlerbehandlung in build/report."""

from __future__ import annotations

from datetime import timedelta

import pytest

from quant import cli
from quant.data import sources
from quant.data.store import RawStore
from test_data_store_clean import T0, make_df


@pytest.fixture
def env(tmp_path, monkeypatch):
    now = [T0]
    store = RawStore(tmp_path / "data", clock=lambda: now[0])
    monkeypatch.setattr("quant.data.store.RawStore", lambda *a, **k: store)
    monkeypatch.setattr(
        cli, "load_universe", lambda: [{"symbol": s} for s in ("AAA", "BAD", "CCC")]
    )
    monkeypatch.setattr(cli, "load_auxiliary", lambda: {})
    monkeypatch.setattr(cli, "universe_start", lambda: "2024-01-01")
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: {"fetch": {"min_interval_seconds": 0, "max_retries": 0, "backoff_base_seconds": 0}},
    )
    monkeypatch.setattr(sources, "fetch_with_retry", lambda fn, *a, **k: fn())
    return store, now


def test_fetch_failure_does_not_stop_others(env, monkeypatch):
    store, _ = env
    calls = []

    def fake(sym, start):
        calls.append(sym)
        if sym == "BAD":
            raise sources.EmptyDataError("leer")
        return make_df()

    monkeypatch.setattr(sources, "fetch_yfinance", fake)
    assert cli._fetch(None, False) == 1
    assert calls == ["AAA", "BAD", "CCC"]
    assert {e["symbol"] for e in store.entries()} == {"AAA", "CCC"}


def test_cache_skips_within_20h(env, monkeypatch):
    _, now = env
    calls = []
    monkeypatch.setattr(sources, "fetch_yfinance", lambda s, st: calls.append(s) or make_df())
    assert cli._fetch(["AAA"], False) == 0
    now[0] = T0 + timedelta(hours=19)
    assert cli._fetch(["AAA"], False) == 0
    assert calls == ["AAA"]
    now[0] = T0 + timedelta(hours=21)
    assert cli._fetch(["AAA"], False) == 0
    assert calls == ["AAA", "AAA"]


def test_build_hash_mismatch_exit_1(env, monkeypatch):
    store, _ = env
    store.write(make_df(), "yfinance", "AAA", {})
    monkeypatch.setattr(RawStore, "verify", lambda self: [])  # Verifikation umgehen
    monkeypatch.setattr(RawStore, "read", lambda self, e: (_ for _ in ()).throw(ValueError("SHA")))
    assert cli._build() == 1


def test_build_without_data_exit_1(env):
    assert cli._build() == 1
