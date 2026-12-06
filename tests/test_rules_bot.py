import json

import numpy as np
import pandas as pd
import pytest

from quant.paper.account import PaperAccount
from quant.rules import registry
from quant.rules.bot import account_name, run_bot
from quant.rules.forward import forward_status
from quant.rules.spec import RuleSpec
from rules_helpers import COSTS, long_prices, service, uni

N = 260
IDX = pd.bdate_range("2023-01-02", periods=N)
SYMS = {"X": "p1", "Y": "p2", "Z": "p3"}
UNI = uni(SYMS)


def _series(crash_x=False):
    t = np.arange(N)
    out = {s: pd.Series(100 * (1.0005 + 0.0001 * i) ** t, index=IDX) for i, s in enumerate(SYMS)}
    if crash_x:
        x = out["X"].copy()
        x.iloc[225:] *= 0.3
        out["X"] = x
    return out


def _env(tmp_path, rebalance_days=5, **kw):
    reg = tmp_path / "rules.jsonl"
    spec = RuleSpec(
        name="bot-a",
        criterion="cost_low",
        top_n=2,
        rebalance_days=rebalance_days,
        groups=("g",),
        **kw,
    )
    registry.register(spec, reg, "s1")
    return reg, tmp_path / "journal"


def _run(reg, jd, prices, **kw):
    return run_bot(
        "bot-a",
        registry_path=reg,
        journal_dir=jd,
        price_service=service(prices, SYMS),
        prices=prices,
        universe=UNI,
        costs_cfg=COSTS,
        **kw,
    )


def _cut(full, day):
    return full[full["date"] <= IDX[day]]


def test_first_run_rebalances_then_idempotent(tmp_path):
    reg, jd = _env(tmp_path)
    full = long_prices(_series())
    pr = _cut(full, 100)
    r = _run(reg, jd, pr)
    assert r["status"] == "rebalanced" and len(r["orders"]) == 2
    acc = PaperAccount.load(account_name("bot-a", 1), journal_dir=jd, universe=UNI, costs=COSTS)
    assert set(acc.positions()) == {"X", "Y"}  # die zwei billigsten
    val = acc.valuation(service(pr, SYMS))
    for p in val["positions"]:  # 50 % je Titel, Toleranz Kosten
        assert p["market_value_eur"] == pytest.approx(0.5 * 1000, rel=0.01)
    assert val["cash_eur"] < 5
    assert all(e.get("reason", "rule:bot-a@v1") == "rule:bot-a@v1" for e in acc.events)
    n_events = len(acc.events)
    r2 = _run(reg, jd, pr)
    assert r2["status"] == "noop"
    acc2 = PaperAccount.load(account_name("bot-a", 1), journal_dir=jd, universe=UNI, costs=COSTS)
    assert len(acc2.events) == n_events
    # Takt: 3 Tage später kein Rebalance, nach 5 Handelstagen ja
    assert _run(reg, jd, _cut(full, 103))["status"] == "no_rebalance"
    assert _run(reg, jd, _cut(full, 105))["status"] == "rebalanced"
    fs = forward_status("bot-a", 1, jd, service(_cut(full, 105), SYMS), reg, benchmark="X")
    assert fs["status"].startswith("zu kurz") and fs["n_days"] >= 1


def test_min_trade_skips(tmp_path):
    reg, jd = _env(tmp_path)
    pr = _cut(long_prices(_series()), 100)
    r = _run(reg, jd, pr, min_trade_eur=10_000)
    assert r["orders"] == [] and len(r["skipped"]) == 2


def test_sells_overweight_with_trend_filter(tmp_path):
    reg, jd = _env(tmp_path, rebalance_days=20, trend_filter=True)
    full = long_prices(_series(crash_x=True))
    r1 = _run(reg, jd, _cut(full, 220))
    assert {o["symbol"] for o in r1["orders"]} == {"X", "Y"}
    r2 = _run(reg, jd, _cut(full, 240))
    assert r2["status"] == "rebalanced"
    assert any(o["symbol"] == "X" and o["side"] == "sell" for o in r2["orders"])
    acc = PaperAccount.load(account_name("bot-a", 1), journal_dir=jd, universe=UNI, costs=COSTS)
    assert set(acc.positions()) == {"Y"}
    val = acc.valuation(service(_cut(full, 240), SYMS))
    y = val["positions"][0]["market_value_eur"]
    assert y == pytest.approx(0.5 * val["total_value_eur"], rel=0.02)  # Rest Cash
    runs = [json.loads(e["text"]) for e in acc.events if e["type"] == "note"]
    assert [x["bot_run"] for x in runs if "bot_run" in x] == [
        str(IDX[220].date()),
        str(IDX[240].date()),
    ]
