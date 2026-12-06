"""Synthetische Daten für Paper-Tests (ohne Netzwerk)."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from quant.paper.prices import PriceService

UNIVERSE = [
    {"symbol": "USA", "currency": "USD", "cost_profile": "p"},
    {"symbol": "EUA", "currency": "EUR", "cost_profile": "p"},
    {"symbol": "SPY", "currency": "USD", "cost_profile": "p"},
]
COSTS = {"profiles": {"p": {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 3.0}}}
DAYS = pd.bdate_range("2024-01-01", periods=10)


def frame(symbol, close, adj=None):
    adj = close if adj is None else adj
    return pd.DataFrame({"date": DAYS, "symbol": symbol, "close": close, "adj_close": adj})


def make_service(fetcher=None, clock=lambda: 1_000.0, cache=60.0) -> PriceService:
    usa = [100.0 + i for i in range(10)]
    prices = pd.concat(
        [
            frame("USA", usa, [x * 0.5 for x in usa]),
            frame("EUA", [50.0 + i for i in range(10)]),
            frame("SPY", [200.0] * 10),
        ],
        ignore_index=True,
    )
    fx = [1.10 + 0.01 * i for i in range(10)]
    aux = pd.DataFrame({"date": DAYS, "symbol": "EURUSD=X", "close": fx})
    return PriceService(
        prices=prices,
        aux=aux,
        fetcher=fetcher,
        clock=clock,
        currencies={u["symbol"]: u["currency"] for u in UNIVERSE},
        cache_seconds=cache,
    )


def t(day: int, hour: int = 12) -> datetime:
    return datetime(2024, 3, day, hour, tzinfo=UTC)
