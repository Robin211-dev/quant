"""RateLimiter, Retry, Spaltenmapping (gemockt) und ein Netzwerktest."""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data import sources
from quant.data.sources import EmptyDataError, RateLimiter, fetch_with_retry, fetch_yfinance


def test_rate_limiter_intervals():
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    rl = RateLimiter(2.0, sleep=sleep, clock=lambda: now[0])
    rl.wait()
    assert sleeps == []
    now[0] += 0.5
    rl.wait()
    assert sleeps == [pytest.approx(1.5)]
    now[0] += 5
    rl.wait()
    assert len(sleeps) == 1


def test_retry_backoff_sequence():
    sleeps: list[float] = []
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 4:
            raise RuntimeError("429")
        return "ok"

    assert fetch_with_retry(fn, 4, 30, sleep=sleeps.append) == "ok"
    assert sleeps == [30, 60, 120]


def test_retry_exhausted_raises():
    sleeps: list[float] = []

    def fn():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fetch_with_retry(fn, 2, 1, sleep=sleeps.append)
    assert sleeps == [1, 2]


def test_empty_data_not_retried():
    sleeps: list[float] = []
    calls = []

    def fn():
        calls.append(1)
        raise EmptyDataError("leer")

    with pytest.raises(EmptyDataError):
        fetch_with_retry(fn, 5, 1, sleep=sleeps.append)
    assert len(calls) == 1 and sleeps == []


def test_fetch_yfinance_empty_raises(monkeypatch):
    class FakeTicker:
        def __init__(self, symbol):
            pass

        def history(self, **kw):
            return pd.DataFrame()

    monkeypatch.setattr("yfinance.Ticker", FakeTicker)
    with pytest.raises(EmptyDataError):
        fetch_yfinance("XXX", "2024-01-01")


def test_fetch_yfinance_mapping(monkeypatch):
    idx = pd.DatetimeIndex(
        pd.to_datetime(["2024-01-02 00:00", "2024-01-03 00:00"]).tz_localize("America/New_York"),
        name="Date",
    )
    raw = pd.DataFrame(
        {
            "Open": [1.0, 2.0],
            "High": [1.5, 2.5],
            "Low": [0.5, 1.5],
            "Close": [1.2, 2.2],
            "Adj Close": [1.1, 2.1],
            "Volume": [100, 200],
            "Dividends": [0.0, 0.1],
            "Stock Splits": [0.0, 0.0],
        },
        index=idx,
    )
    seen = {}

    class FakeTicker:
        def __init__(self, symbol):
            seen["symbol"] = symbol

        def history(self, **kw):
            seen.update(kw)
            return raw

    monkeypatch.setattr("yfinance.Ticker", FakeTicker)
    df = fetch_yfinance("SPY", "2024-01-01")
    assert list(df.columns) == sources.COLUMNS
    assert df["date"].dt.tz is None
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-02")
    assert df["adj_close"].tolist() == [1.1, 2.1]
    assert seen["auto_adjust"] is False and seen["actions"] is True
    assert seen["interval"] == "1d" and seen["start"] == "2024-01-01"


@pytest.mark.network
def test_fetch_spy_network():
    df = fetch_yfinance("SPY", "2024-01-01")
    assert len(df) > 100 and list(df.columns) == sources.COLUMNS
