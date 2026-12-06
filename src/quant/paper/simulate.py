"""Zeitreise-Simulation (historisch, ohne Journal): Kauf an Tag X, Verkauf an Tag Y.

Total Return über adj_close (inkl. Dividenden), FX je Tag, Kosten bei Kauf und Verkauf.
Kauf je Titel zum Schluss am ersten Handelstag ≥ buy_date, Verkauf zum Schluss am letzten
Handelstag ≤ sell_date. Der letzte Punkt des Wertverlaufs ist nach Verkaufskosten.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant.paper.account import cost_profile_for, trade_cost_eur
from quant.paper.prices import PriceError, PriceService

BENCHMARK = "SPY"


@dataclass
class SimResult:
    values: pd.Series  # EUR je Tag
    start_value: float
    end_value: float
    total_return: float
    max_drawdown: float
    costs_eur: float
    per_symbol: dict[str, dict] = field(default_factory=dict)
    benchmark_values: pd.Series | None = None
    benchmark_end_value: float | None = None
    benchmark_return: float | None = None


def _max_dd(v: pd.Series) -> float:
    return float((v / v.cummax() - 1).min())


def _run(
    svc: PriceService,
    symbols: list[str],
    weights: list[float],
    amount: float,
    buy_date: pd.Timestamp,
    sell_date: pd.Timestamp,
    universe: list[dict] | None,
    costs: dict | None,
) -> tuple[pd.Series, float, dict[str, dict]]:
    legs, per = [], {}
    for sym, w in zip(symbols, weights, strict=True):
        if w <= 0:
            continue  # Gewicht 0: Titel wird nicht gekauft
        tr = svc.series(sym, "adj_close")
        eur_fx = (svc.eur_series(sym, "close") / svc.series(sym, "close")).dropna()  # 1/FX
        tr = tr.reindex(eur_fx.index).dropna()  # nur Tage mit EUR-Kurs (FX ab 2003-12)
        after = tr.index[tr.index >= buy_date]
        before = tr.index[tr.index <= sell_date]
        if len(after) == 0 or len(before) == 0 or after[0] > before[-1]:
            raise PriceError(
                f"{sym}: keine Handelstage mit EUR-Kurs zwischen {buy_date:%F} und "
                f"{sell_date:%F} (EUR/USD-Reihe beginnt {eur_fx.index[0]:%F})"
            )
        d0, d1 = after[0], before[-1]
        alloc = amount * w
        profile = cost_profile_for(sym, universe, costs)
        buy_cost = trade_cost_eur(profile, alloc)
        if buy_cost >= alloc:
            raise ValueError(f"{sym}: Betrag {alloc:.2f} EUR deckt die Kosten nicht")
        units = (alloc - buy_cost) / (tr[d0] * eur_fx[d0])  # adj-Einheiten
        leg = (units * tr * eur_fx)[d0:d1]
        sell_cost = trade_cost_eur(profile, float(leg.iloc[-1]))
        per[sym] = {
            "buy_date": d0,
            "sell_date": d1,
            "alloc_eur": alloc,
            "buy_cost_eur": buy_cost,
            "sell_cost_eur": sell_cost,
            "gross_end_eur": float(leg.iloc[-1]),
        }
        legs.append((sym, alloc, leg, d0, d1, sell_cost))
    idx = pd.DatetimeIndex(sorted(set().union(*[set(leg.index) for _, _, leg, *_ in legs])))
    total = pd.Series(0.0, index=idx)
    for _sym, alloc, leg, d0, _d1, sell_cost in legs:
        s = leg.copy()
        s.iloc[-1] -= sell_cost
        s = s.reindex(idx).ffill()
        s[idx < d0] = alloc  # vor dem Kauf: Cash
        total = total + s
    cost = sum(p["buy_cost_eur"] + p["sell_cost_eur"] for p in per.values())
    return total, float(cost), per


def simulate_hold(
    symbols: list[str],
    amount_eur: float,
    buy_date,
    sell_date,
    weights: list[float] | None = None,
    service: PriceService | None = None,
    universe: list[dict] | None = None,
    costs: dict | None = None,
    benchmark: str | None = BENCHMARK,
) -> SimResult:
    if not symbols:
        raise ValueError("Keine Symbole")
    if not amount_eur > 0:
        raise ValueError("Betrag muss positiv sein")
    b, s = pd.Timestamp(buy_date).normalize(), pd.Timestamp(sell_date).normalize()
    if not s > b:
        raise ValueError("sell_date muss nach buy_date liegen")
    if weights is None:
        w = [1.0 / len(symbols)] * len(symbols)
    else:
        if len(weights) != len(symbols) or any(x < 0 for x in weights) or sum(weights) <= 0:
            raise ValueError("Ungültige Gewichte")
        w = [x / sum(weights) for x in weights]
    svc = service or PriceService()
    values, cost, per = _run(svc, symbols, w, amount_eur, b, s, universe, costs)
    res = SimResult(
        values=values,
        start_value=amount_eur,
        end_value=float(values.iloc[-1]),
        total_return=float(values.iloc[-1]) / amount_eur - 1,
        max_drawdown=_max_dd(values),
        costs_eur=cost,
        per_symbol=per,
    )
    if benchmark:
        bv, _, _ = _run(svc, [benchmark], [1.0], amount_eur, b, s, universe, costs)
        res.benchmark_values = bv
        res.benchmark_end_value = float(bv.iloc[-1])
        res.benchmark_return = float(bv.iloc[-1]) / amount_eur - 1
    return res
