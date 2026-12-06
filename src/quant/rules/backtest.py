"""Kausaler Backtest einer Regel über die ganze Historie.

Annahmen (auch im Bericht genannt):
- Bestandssimulation wie der Paper-Bot (``drift_v1``): Gewichte driften mit den Kursen; nur an
  Rebalance-Tagen (alle ``rebalance_days`` HANDELSTAGE des Vereinigungskalenders ab Start) wird
  auf die Zielgewichte gehandelt, und nur Abweichungen ≥ ``min_trade_eur`` (wie der Bot).
- Entscheidung und Handel zum Schluss am Tag d (Scores aus Daten ≤ d); Rendite ab d+1.
- Kosten je gehandeltem Symbol: |Δw|·(half_spread+slippage+fee_bps) + Fixgebühr/aktueller
  Depotwert (Depotwert startet bei ``portfolio_value_eur`` und wächst mit der Strategie).
- Kein Zins auf Cash (konservativ). Renditen in Lokalwährung (keine FX-Umrechnung).
- Benchmarks sind echtes Buy-and-Hold (einmal kaufen, Gewichte driften).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant.backtest.engine import CostModel
from quant.overview.ranking import cost_roundtrip_bps
from quant.rules.signals import adj_by_symbol, score_panel, trend_ok, var_panel
from quant.rules.spec import RuleError, RuleSpec
from quant.validation.metrics import sharpe_difference_test, summarize

PPY = 252


def eligible_universe(
    spec: RuleSpec, universe: list[dict], available: set[str] | None = None
) -> list[dict]:
    """Universum gefiltert nach symbols bzw. groups und Survivorship."""
    out = []
    for u in universe:
        if spec.symbols is not None:
            if u["symbol"] not in spec.symbols:
                continue
        elif u["group"] not in spec.groups:
            continue
        if spec.exclude_high_survivorship and u.get("survivorship") == "high":
            continue
        if available is not None and u["symbol"] not in available:
            continue
        out.append(u)
    return out


def cost_model_for(u: dict, costs_cfg: dict, portfolio_value_eur: float) -> CostModel:
    p = costs_cfg["profiles"][u["cost_profile"]]
    return CostModel(
        variable_bps=float(p.get("half_spread_bps", 0.0))
        + float(p.get("slippage_bps", 0.0))
        + float(p.get("fee_bps", 0.0)),
        fixed_bps=float(p.get("fee_fixed_eur", 0.0)) / float(portfolio_value_eur) * 1e4,
    )


def cost_bps_map(units: list[dict], costs_cfg: dict, portfolio_value_eur: float) -> dict:
    return {
        u["symbol"]: cost_roundtrip_bps(
            costs_cfg["profiles"][u["cost_profile"]], portfolio_value_eur
        )
        for u in units
    }


def select_weights(
    spec: RuleSpec, scores: pd.Series, trend: pd.Series | None, sigma: pd.Series | None
) -> dict[str, float]:
    """Zielgewichte aus Scores eines Tages (Index Symbol). Rest ist Cash."""
    ok = scores.notna()
    if spec.weighting == "inverse_vol":
        if sigma is None:
            raise RuleError("inverse_vol braucht Volatilitätsprognosen")
        ok &= sigma.reindex(scores.index).gt(0)
    cand = scores[ok]
    if cand.empty:
        return {}
    order = np.argsort(-cand.to_numpy(float), kind="stable")
    chosen = [str(cand.index[i]) for i in order[: spec.top_n]]
    if spec.trend_filter:
        chosen = [s for s in chosen if trend is not None and bool(trend.get(s, False))]
    if not chosen:
        return {}
    if spec.weighting == "equal":
        return {s: 1.0 / spec.top_n for s in chosen}
    inv = np.array([1.0 / float(sigma[s]) for s in chosen])
    w = inv / inv.sum() * len(chosen) / spec.top_n
    return dict(zip(chosen, w.tolist(), strict=True))


@dataclass
class Series3:
    net: pd.Series
    gross: pd.Series
    cost: pd.Series
    turnover: pd.Series
    n_trades: int
    metrics: dict


@dataclass
class RuleBacktest:
    spec: RuleSpec
    symbols: list[str]
    net: pd.Series
    gross: pd.Series
    cost: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    rebalances: list[dict]
    n_trades: int
    turnover_pa: float
    metrics: dict
    cost_share: float
    bench_ew: Series3
    bench_spy: Series3 | None
    vs_bench: dict
    vs_spy: dict | None
    portfolio_value_eur: float
    start: pd.Timestamp
    end: pd.Timestamp
    notes: list[str] = field(default_factory=list)


def simulate_holdings(
    targets: dict[pd.Timestamp, dict[str, float]],
    rets: pd.DataFrame,
    var_rate: dict[str, float],
    fee_eur: dict[str, float],
    portfolio_value_eur: float,
    min_trade_eur: float = 25.0,
):
    """Bestandssimulation. targets: Rebalance-Tag → Zielgewichte (fehlende Symbole = 0).

    Ablauf je Tag t: (1) Rendite von t auf den Bestand vom Schluss t-1, Gewichte driften;
    (2) falls t Rebalance-Tag: Handel zum Schluss t auf die Ziele (nur |Δ|·Wert ≥ min_trade),
    Kosten als Anteil des aktuellen Depotwerts, vom Depot abgezogen.
    """
    syms = list(rets.columns)
    R = rets.to_numpy(float)
    vr = np.array([var_rate[s] for s in syms])
    fe = np.array([fee_eur[s] for s in syms])
    w = np.zeros(len(syms))
    value = float(portfolio_value_eur)
    n = len(rets)
    gross, cost, turn = np.zeros(n), np.zeros(n), np.zeros(n)
    n_trades = 0
    for i, t in enumerate(rets.index):
        r = R[i]
        g = float(w @ r)
        cash = 1.0 - w.sum()
        hold = w * (1 + r)
        tot = cash + hold.sum()  # = 1 + g
        w = hold / tot
        value *= tot
        gross[i] = g
        if t in targets:
            tgt = np.array([targets[t].get(s, 0.0) for s in syms])
            dw = tgt - w
            mask = np.abs(dw) * value >= min_trade_eur
            dw = np.where(mask, dw, 0.0)
            c = float((np.abs(dw) * vr).sum() + (fe * mask).sum() / value)
            # Kosten gehen vom Depot ab: neue Gewichte relativ zum Wert nach Kosten; reicht
            # das Cash nicht, werden die Positionen anteilig gekürzt (Summe ≤ 1)
            w = (w + dw) / (1.0 - c) if c < 1 else np.zeros_like(w)
            if w.sum() > 1.0:
                w = w / w.sum()
            value *= 1.0 - c
            cost[i] = c
            turn[i] = float(np.abs(dw).sum())
            n_trades += int(mask.sum())
    idx = rets.index
    g_s = pd.Series(gross, index=idx)
    c_s = pd.Series(cost, index=idx)
    # Nettorendite des Tages: Bruttorendite, danach Kosten auf den (gewachsenen) Wert
    net = (1 + g_s) * (1 - c_s) - 1
    return net, g_s, c_s, pd.Series(turn, index=idx), n_trades


def _sim(targets, rets, models: dict[str, CostModel], pv, min_trade):
    var_rate = {s: models[s].variable_bps / 1e4 for s in rets.columns}
    fee = {s: models[s].fixed_bps / 1e4 * pv for s in rets.columns}
    return simulate_holdings(targets, rets, var_rate, fee, pv, min_trade)


def _pack(net, gross, cost, turn, n_trades) -> Series3:
    return Series3(net, gross, cost, turn, n_trades, summarize(net))


def backtest_rule(
    spec: RuleSpec,
    prices: pd.DataFrame,
    universe: list[dict],
    costs_cfg: dict,
    portfolio_value_eur: float = 1000,
    start=None,
    end=None,
    cache_dir=None,
    snapshot_id: str | None = None,
    garch_min_train: int = 1000,
    garch_refit: int = 21,
    min_trade_eur: float = 25.0,
) -> RuleBacktest:
    have = set(prices["symbol"].astype(str).unique())
    units = eligible_universe(spec, universe, have)
    symbols = [u["symbol"] for u in units]
    if len(symbols) < spec.top_n:
        raise RuleError(f"Nur {len(symbols)} Symbole im Universum der Regel, top_n={spec.top_n}")
    by_sym = {u["symbol"]: u for u in units}
    models = {s: cost_model_for(by_sym[s], costs_cfg, portfolio_value_eur) for s in symbols}

    need_var = spec.criterion == "vol_forecast_low" or spec.weighting == "inverse_vol"
    var = (
        var_panel(prices, symbols, cache_dir, snapshot_id, garch_min_train, garch_refit)
        if need_var
        else None
    )
    scores = score_panel(
        prices,
        symbols,
        spec.criterion,
        cost_bps_map(units, costs_cfg, portfolio_value_eur),
        cache_dir,
        snapshot_id,
        garch_min_train,
        garch_refit,
        var=var,
    )
    trend = trend_ok(prices, symbols) if spec.trend_filter else None
    sigma = np.sqrt(var.where(var > 0)) if var is not None else None

    valid = scores.notna()
    if spec.weighting == "inverse_vol":
        valid &= sigma.gt(0)
    enough = valid.sum(axis=1) >= spec.top_n
    if start is not None:
        enough &= scores.index >= pd.Timestamp(start)
    if end is not None:
        enough &= scores.index <= pd.Timestamp(end)
    if not enough.any():
        raise RuleError("Nie genug gültige Scores für top_n (zu wenig Historie)")
    first = scores.index[np.argmax(enough.to_numpy())]
    cal = scores.index[scores.index >= first]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    if len(cal) < 3:
        raise RuleError("Zeitraum zu kurz")

    adj = adj_by_symbol(prices, symbols)
    rets = pd.DataFrame(
        {s: adj[s].pct_change().reindex(cal).fillna(0.0) for s in symbols if s in adj},
        index=cal,
    ).reindex(columns=symbols, fill_value=0.0)

    rows, recs, targets = {}, [], {}
    for i in range(0, len(cal), spec.rebalance_days):
        d = cal[i]
        w = select_weights(
            spec,
            scores.loc[d],
            trend.loc[d] if trend is not None else None,
            sigma.loc[d] if sigma is not None else None,
        )
        rows[d] = pd.Series({s: w.get(s, 0.0) for s in symbols})
        targets[d] = w
        recs.append({"date": d, "symbols": list(w), "weights": w})
    weights = pd.DataFrame(rows).T.reindex(cal).ffill().fillna(0.0)[symbols]

    pv = float(portfolio_value_eur)
    rule = _pack(*_sim(targets, rets, models, pv, min_trade_eur))

    # Benchmark A: gleichgewichtetes Buy-and-Hold (Constant Mix) der Symbole mit Kurs am Start
    live = [s for s in symbols if s in adj and adj[s].index[0] <= cal[0]]
    ew = _pack(*_sim({cal[0]: {s: 1.0 / len(live) for s in live}}, rets, models, pv, 0.0))

    spy = None
    notes: list[str] = []
    spy_u = next((u for u in universe if u["symbol"] == "SPY"), None)
    spy_adj = adj_by_symbol(prices, ["SPY"]).get("SPY")
    if spy_u is not None and spy_adj is not None and spy_adj.index[0] <= cal[0]:
        sr = pd.DataFrame({"SPY": spy_adj.pct_change().reindex(cal).fillna(0.0)})
        spy = _pack(
            *_sim(
                {cal[0]: {"SPY": 1.0}},
                sr,
                {"SPY": cost_model_for(spy_u, costs_cfg, portfolio_value_eur)},
                pv,
                0.0,
            )
        )
    else:
        notes.append("SPY nicht verfügbar: kein SPY-Vergleich")

    vs_bench = sharpe_difference_test(rule.net, ew.net)
    vs_spy = sharpe_difference_test(rule.net, spy.net) if spy is not None else None
    gsum = float(rule.gross.sum())
    return RuleBacktest(
        spec=spec,
        symbols=symbols,
        net=rule.net,
        gross=rule.gross,
        cost=rule.cost,
        turnover=rule.turnover,
        weights=weights,
        rebalances=recs,
        n_trades=rule.n_trades,
        turnover_pa=float(rule.turnover.mean() * PPY),
        metrics=rule.metrics,
        cost_share=float(rule.cost.sum() / gsum) if gsum > 0 else float("nan"),
        bench_ew=ew,
        bench_spy=spy,
        vs_bench=vs_bench,
        vs_spy=vs_spy,
        portfolio_value_eur=float(portfolio_value_eur),
        start=cal[0],
        end=cal[-1],
        notes=notes,
    )
