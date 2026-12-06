"""Synthetische Daten für Regeltests (ohne Netzwerk, EUR-only, keine FX)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.paper.prices import PriceService

COSTS = {
    "portfolio_value_eur": 1000,
    "profiles": {
        "p": {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 3.0},
        "p1": {"fee_fixed_eur": 1.0, "half_spread_bps": 1.0, "slippage_bps": 1.0},
        "p2": {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 2.0},
        "p3": {"fee_fixed_eur": 1.0, "half_spread_bps": 8.0, "slippage_bps": 2.0},
    },
}


def uni(symbols: dict[str, str], group="g", surv="low") -> list[dict]:
    return [
        {
            "symbol": s,
            "name": s,
            "group": group,
            "survivorship": surv,
            "cost_profile": prof,
            "calendar": "X",
            "currency": "EUR",
        }
        for s, prof in symbols.items()
    ]


def long_prices(series: dict[str, pd.Series]) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {"date": s.index, "symbol": k, "close": s.to_numpy(), "adj_close": s.to_numpy()}
        )
        for k, s in series.items()
    ]
    return pd.concat(frames, ignore_index=True)


def walk(n: int, seed: int, vol=0.01, start="2010-01-04") -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0, vol, n)), index=idx)


def service(prices: pd.DataFrame, symbols) -> PriceService:
    return PriceService(
        prices=prices,
        aux=None,
        currencies={s: "EUR" for s in symbols},
        cache_seconds=60.0,
    )
