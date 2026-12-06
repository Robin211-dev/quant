"""Mechanischer Paper-Bot: führt eine registrierte Regel im Paper-Konto aus."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd

from quant.config import load_settings
from quant.paper.account import AccountError, PaperAccount
from quant.rules import registry
from quant.rules.backtest import (
    cost_bps_map,
    eligible_universe,
    select_weights,
)
from quant.rules.signals import score_panel, trend_ok, var_panel


def account_name(name: str, version: int) -> str:
    return f"bot-{name}-v{version}"


def _runs(acc: PaperAccount) -> list[dict]:
    out = []
    for e in acc.events:
        if e["type"] != "note":
            continue
        try:
            d = json.loads(e["text"])
        except (ValueError, TypeError):
            continue
        if isinstance(d, dict) and "bot_run" in d:
            out.append(d)
    return out


def run_bot(
    name: str,
    version: int | None = None,
    *,
    registry_path,
    journal_dir,
    price_service,
    prices: pd.DataFrame,
    universe: list[dict],
    costs_cfg: dict,
    min_trade_eur: float = 25,
    cache_dir=None,
    snapshot_id: str | None = None,
    portfolio_value_eur: float | None = None,
    garch_min_train: int = 1000,
    garch_refit: int = 21,
    ts=None,
) -> dict:
    entry = registry.get(name, version, registry_path)
    version = entry["version"]
    spec = registry.spec_of(entry)
    acc_name = account_name(name, version)
    kw = {"journal_dir": journal_dir, "universe": universe, "costs": costs_cfg}
    try:
        acc = PaperAccount.load(acc_name, **kw)
    except AccountError:
        acc = PaperAccount.create(acc_name, ts=ts, **kw)
        acc.note(
            json.dumps(
                {
                    "rule": name,
                    "version": version,
                    "spec_hash": entry["spec_hash"],
                    "registered_at": entry["registered_at"],
                },
                sort_keys=True,
            ),
            ts=ts,
        )

    d_last = pd.Timestamp(prices["date"].max())
    day = str(d_last.date())
    runs = _runs(acc)
    if runs and pd.Timestamp(max(r["bot_run"] for r in runs)) >= d_last:
        return {
            "status": "noop",
            "date": day,
            "orders": [],
            "skipped": [],
            "value_eur": acc.valuation(price_service)["total_value_eur"],
        }

    units = eligible_universe(spec, universe, set(prices["symbol"].astype(str).unique()))
    symbols = [u["symbol"] for u in units]
    pv = float(portfolio_value_eur or load_settings()["paper"]["start_cash_eur"])

    # Rebalance-Takt: erster Lauf, sonst Handelstage seit letztem Rebalance
    last_rb = [r for r in runs if r.get("rebalance")]
    cal = pd.DatetimeIndex(
        sorted(prices.loc[prices["symbol"].isin(symbols), "date"].map(pd.Timestamp).unique())
    )
    if not last_rb:
        do_rb = True
    else:
        since = pd.Timestamp(last_rb[-1]["bot_run"])
        do_rb = int(((cal > since) & (cal <= d_last)).sum()) >= spec.rebalance_days

    orders: list[dict] = []
    skipped: list[dict] = []
    if do_rb:
        var = (
            var_panel(prices, symbols, cache_dir, snapshot_id, garch_min_train, garch_refit)
            if spec.criterion == "vol_forecast_low" or spec.weighting == "inverse_vol"
            else None
        )
        scores = score_panel(
            prices,
            symbols,
            spec.criterion,
            cost_bps_map(units, costs_cfg, pv),
            cache_dir,
            snapshot_id,
            garch_min_train,
            garch_refit,
            var=var,
        )
        sub = scores.loc[:d_last]
        if sub.empty or (d_last - sub.index[-1]).days > 7:
            raise AccountError("Keine aktuellen Scores zum Datenstand")
        row = sub.iloc[-1]
        trend = trend_ok(prices, symbols).loc[:d_last].iloc[-1] if spec.trend_filter else None
        sigma = np.sqrt(var.where(var > 0)).loc[:d_last].iloc[-1] if var is not None else None
        weights = select_weights(spec, row, trend, sigma)
        orders, skipped = _rebalance(acc, spec, entry, weights, price_service, min_trade_eur, ts)

    acc.note(
        json.dumps(
            {"bot_run": day, "rebalance": bool(do_rb), "n_orders": len(orders)}, sort_keys=True
        ),
        ts=ts,
    )
    return {
        "status": "rebalanced" if do_rb else "no_rebalance",
        "date": day,
        "weights": weights if do_rb else {},
        "orders": orders,
        "skipped": skipped,
        "value_eur": acc.valuation(price_service)["total_value_eur"],
    }


def _rebalance(acc, spec, entry, weights, svc, min_trade_eur, ts):
    reason = f"rule:{spec.name}@v{entry['version']}"
    extra_buy, extra_sell = {}, {}
    rule_tag = f"{spec.name}@v{entry['version']}"
    if "rule" in inspect.signature(acc.buy).parameters:
        extra_buy["rule"] = rule_tag
    if "rule" in inspect.signature(acc.sell).parameters:
        extra_sell["rule"] = rule_tag
    val = acc.valuation(svc)
    total = val["total_value_eur"]
    mv = {p["symbol"]: p["market_value_eur"] for p in val["positions"]}
    targets = {s: w * total for s, w in weights.items()}
    orders, skipped = [], []

    def skip(sym, side, eur, why):
        skipped.append({"symbol": sym, "side": side, "eur": float(eur), "reason": why})

    for sym in sorted(set(mv) | set(targets)):
        diff = targets.get(sym, 0.0) - mv.get(sym, 0.0)
        if diff >= 0:
            continue
        if -diff < min_trade_eur:
            skip(sym, "sell", -diff, "unter min_trade_eur")
            continue
        q = svc.last_close(sym)
        try:
            if sym not in targets:
                ev = acc.sell(sym, qty="all", reason=reason, quote=q, ts=ts, **extra_sell)
            else:
                ev = acc.sell(
                    sym, qty=-diff / q.price_eur, reason=reason, quote=q, ts=ts, **extra_sell
                )
        except AccountError as exc:
            skip(sym, "sell", -diff, str(exc))
            continue
        orders.append(
            {"symbol": sym, "side": "sell", "qty": ev["qty"], "eur": ev["qty"] * ev["price_eur"]}
        )
    for sym in sorted(targets):
        diff = targets[sym] - mv.get(sym, 0.0)
        if diff <= 0:
            continue
        if diff < min_trade_eur:
            skip(sym, "buy", diff, "unter min_trade_eur")
            continue
        amount = min(diff, acc.cash)
        if amount < min_trade_eur and amount < diff:
            skip(sym, "buy", diff, "nicht genug Cash")
            continue
        q = svc.last_close(sym)
        try:
            ev = acc.buy(sym, eur_amount=amount, reason=reason, quote=q, ts=ts, **extra_buy)
        except AccountError as exc:
            skip(sym, "buy", diff, str(exc))
            continue
        orders.append(
            {"symbol": sym, "side": "buy", "qty": ev["qty"], "eur": ev["qty"] * ev["price_eur"]}
        )
    return orders, skipped
