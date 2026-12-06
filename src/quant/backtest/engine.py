"""Minimale, vektorisierte Backtest-Engine (Einzel-Asset, täglich, Close-to-Close).

Zeitkonvention:
    ``target[t]`` ist die gewünschte Position, berechnet aus Daten bis Schluss t.
    Gehandelt wird zum Schluss t + lag (lag >= 0, Default 0) – die Position ist dann
    für die Rendite (t+lag, t+lag+1] investiert:

        held[t] = target[t - 1 - lag]
        gross[t] = held[t] * ret[t]
        turnover[t] = |held[t] - held[t-1]|        (Umschichtung zum Schluss t-1)
        cost[t] = turnover[t] * variable_rate + 1[turnover[t] > 0] * fixed_rate
        net[t] = gross[t] - cost[t]

    Die Kosten werden der Periode zugeschlagen, deren Halteposition durch den Trade
    entstand. Ohne Kostenmodell gibt es keine Ergebnisse (CostModel ist Pflicht).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class CostModel:
    """Kosten je Trade-Seite. variable_bps wirkt proportional zur Umschichtung,
    fixed_bps (Fixgebühr / Depotwert) je Tag mit Trade."""

    variable_bps: float
    fixed_bps: float = 0.0

    def __post_init__(self):
        if self.variable_bps < 0 or self.fixed_bps < 0:
            raise ValueError("Kosten dürfen nicht negativ sein")

    def scaled(self, factor: float) -> CostModel:
        return CostModel(self.variable_bps * factor, self.fixed_bps * factor)

    @classmethod
    def from_config(cls, profile: str, path: str | Path = "config/costs.yaml") -> CostModel:
        cfg = yaml.safe_load(Path(path).read_text())
        p = cfg["profiles"][profile]
        fixed_bps = p.get("fee_fixed_eur", 0.0) / cfg["portfolio_value_eur"] * 1e4
        return cls(
            variable_bps=p.get("half_spread_bps", 0.0)
            + p.get("slippage_bps", 0.0)
            + p.get("fee_bps", 0.0),
            fixed_bps=fixed_bps,
        )


@dataclass
class BacktestResult:
    net: pd.Series
    gross: pd.Series
    cost: pd.Series
    held: pd.Series
    turnover: pd.Series

    @property
    def total_cost(self) -> float:
        return float(self.cost.sum())

    @property
    def annual_turnover(self) -> float:
        return float(self.turnover.mean() * 252)


def run_backtest(
    target: pd.Series, returns: pd.Series, costs: CostModel, lag: int = 0
) -> BacktestResult:
    """target: gewünschte Position je Tag (z. B. 0/1 oder -1..1), returns: einfache
    Close-to-Close-Rendite r[t] = P[t]/P[t-1] - 1 (Total Return). Gleicher Index."""
    if not isinstance(costs, CostModel):
        raise TypeError("Ein CostModel ist Pflicht (Regel: Kosten immer einrechnen)")
    if lag < 0:
        raise ValueError("lag >= 0")
    if not target.index.equals(returns.index):
        raise ValueError("target und returns brauchen denselben Index")
    if not target.index.is_monotonic_increasing:
        raise ValueError("Index muss aufsteigend sein")
    held = target.shift(1 + lag).fillna(0.0).astype(float)
    turnover = held.diff().abs()
    turnover.iloc[0] = abs(held.iloc[0])
    var_rate = costs.variable_bps / 1e4
    fix_rate = costs.fixed_bps / 1e4
    cost = turnover * var_rate + (turnover > 0).astype(float) * fix_rate
    gross = held * returns.fillna(0.0)
    net = gross - cost
    return BacktestResult(net=net, gross=gross, cost=cost, held=held, turnover=turnover)


def buy_and_hold(returns: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=returns.index)


def cost_sensitivity(
    target: pd.Series, returns: pd.Series, costs: CostModel, multipliers=(1.0, 2.0, 4.0)
) -> dict[float, pd.Series]:
    return {m: run_backtest(target, returns, costs.scaled(m)).net for m in multipliers}


def to_float_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)
