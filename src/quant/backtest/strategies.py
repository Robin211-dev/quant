"""Regelbasierte Baseline-Strategien (long/flat, ausschließlich kausal).

Jede Funktion bekommt adj_close eines Symbols und liefert die Zielposition (0/1) je Tag t,
berechnet aus Daten bis einschließlich t (rolling ohne center). Warmup-NaN → 0. Die
Engine setzt daraus die Position für t+1.
"""

from __future__ import annotations

import pandas as pd


def _sma(price: pd.Series, n: int) -> pd.Series:
    return price.rolling(n, min_periods=n).mean()


def _to_position(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    valid = pd.concat(inputs, axis=1).notna().all(axis=1)
    return (cond & valid).astype(float)


def buy_and_hold(price: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=price.index)


def sma_cross(price: pd.Series, fast: int, slow: int) -> pd.Series:
    f, s = _sma(price, fast), _sma(price, slow)
    return _to_position(f > s, f, s)


def price_above_sma(price: pd.Series, n: int) -> pd.Series:
    s = _sma(price, n)
    return _to_position(price > s, s)


RULES: dict[str, tuple] = {
    "sma_cross_10_50": (sma_cross, {"fast": 10, "slow": 50}),
    "sma_cross_20_100": (sma_cross, {"fast": 20, "slow": 100}),
    "sma_cross_50_200": (sma_cross, {"fast": 50, "slow": 200}),
    "price_above_sma_50": (price_above_sma, {"n": 50}),
    "price_above_sma_100": (price_above_sma, {"n": 100}),
    "price_above_sma_200": (price_above_sma, {"n": 200}),
}

MAX_WARMUP = 200  # längster SMA-Zeitraum in RULES
