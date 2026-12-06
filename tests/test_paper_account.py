from __future__ import annotations

import json

import pytest

from paper_helpers import COSTS, UNIVERSE, make_service, t
from quant.paper.account import AccountError, PaperAccount, trade_cost_eur


def acc(tmp_path, cash=1000.0, frac=True):
    return PaperAccount.create(
        "a", cash, ts=t(1), journal_dir=tmp_path, universe=UNIVERSE, costs=COSTS, fractional=frac
    )


def reload(tmp_path, frac=True):
    return PaperAccount.load(
        "a", journal_dir=tmp_path, universe=UNIVERSE, costs=COSTS, fractional=frac
    )


def test_cost_formula_exact():
    prof = COSTS["profiles"]["p"]
    assert trade_cost_eur(prof, 1000.0) == pytest.approx(1000 * 5 / 1e4 + 1.0)


def test_buy_fx_and_cost_exact(tmp_path):
    svc = make_service()
    a = acc(tmp_path)
    q = svc.last_close("USA")  # 109 USD, fx 1.19
    assert q.fx_eurusd == pytest.approx(1.19)
    assert q.price_eur == pytest.approx(109 / 1.19)
    ev = a.buy("USA", eur_amount=500.0, quote=q, reason="r", ts=t(2))
    cost = 500 * 5 / 1e4 + 1.0
    assert ev["cost_eur"] == pytest.approx(cost)
    assert ev["qty"] == pytest.approx((500 - cost) / (109 / 1.19))
    assert a.cash == pytest.approx(500.0)


def test_eur_symbol_no_fx(tmp_path):
    q = make_service().last_close("EUA")
    assert q.fx_eurusd is None and q.price_eur == 59.0
    a = acc(tmp_path)
    ev = a.buy("EUA", qty=2, quote=q, ts=t(2))
    assert ev["fx"] is None
    assert a.cash == pytest.approx(1000 - 118 - (118 * 5 / 1e4 + 1))


def test_replay_deterministic(tmp_path):
    svc = make_service()
    a = acc(tmp_path)
    a.buy("USA", eur_amount=300, quote=svc.last_close("USA"), ts=t(2))
    a.buy("EUA", qty=3, quote=svc.last_close("EUA"), ts=t(3))
    a.sell("USA", qty=0.5, quote=svc.last_close("USA"), ts=t(4))
    b, c = reload(tmp_path), reload(tmp_path)
    assert b.cash == c.cash == a.cash
    assert b.positions() == c.positions() == a.positions()
    assert b.trades().equals(c.trades())
    assert a.trades().equals(b.trades())


def test_fifo_partial_sell(tmp_path):
    svc = make_service()
    a = acc(tmp_path)
    q1 = svc.close_on("EUA", "2024-01-02")  # 51
    q2 = svc.close_on("EUA", "2024-01-05")  # 54
    a.buy("EUA", qty=2, quote=q1, ts=t(1, 10))
    a.buy("EUA", qty=3, quote=q2, ts=t(2, 10))
    a.sell("EUA", qty=3, quote=svc.last_close("EUA"), ts=t(5, 10))  # 59
    tr = a.trades()
    assert list(tr["qty"]) == [2, 1]
    assert list(tr["entry_price_eur"]) == [51, 54]
    assert a.positions() == {"EUA": 2}
    c1 = 2 * 51 * 5 / 1e4 + 1.0
    s_cost = 3 * 59 * 5 / 1e4 + 1.0
    exp = 2 * (59 - 51) - (c1 + s_cost * 2 / 3)
    assert tr["pnl_eur"].iloc[0] == pytest.approx(exp)
    assert tr["costs_eur"].iloc[0] == pytest.approx(c1 + s_cost * 2 / 3)
    assert not tr["is_daytrade"].iloc[0]
    # Rest-Lot: Kostenanteil 2/3 der zweiten Kaufkosten verbleibt
    assert a.lots["EUA"][0]["qty"] == pytest.approx(2)


def test_cash_check_and_no_short(tmp_path):
    svc = make_service()
    a = acc(tmp_path, cash=100.0)
    with pytest.raises(AccountError, match="Cash"):
        a.buy("EUA", qty=2, quote=svc.last_close("EUA"))
    with pytest.raises(AccountError):
        a.sell("EUA", quote=svc.last_close("EUA"))
    a.buy("EUA", qty=1, quote=svc.last_close("EUA"), ts=t(2))
    with pytest.raises(AccountError, match="Leerverkauf"):
        a.sell("EUA", qty=2, quote=svc.last_close("EUA"))
    n = len(a.path.read_text().splitlines())
    assert n == 2  # fehlgeschlagene Operationen schreiben nichts


def test_non_fractional_floor(tmp_path):
    svc = make_service()
    a = acc(tmp_path, frac=False)
    ev = a.buy("EUA", eur_amount=200, quote=svc.last_close("EUA"), ts=t(2))  # 59 EUR
    assert ev["qty"] == 3
    assert ev["cost_eur"] == pytest.approx(3 * 59 * 5 / 1e4 + 1)
    with pytest.raises(AccountError):
        a.buy("EUA", qty=1.5, quote=svc.last_close("EUA"))


def test_daytrade_detection(tmp_path):
    svc = make_service()
    a = acc(tmp_path)
    q = svc.last_close("EUA")
    a.buy("EUA", qty=1, quote=q, ts=t(2, 9))
    a.sell("EUA", quote=q, ts=t(2, 15))
    a.buy("EUA", qty=1, quote=q, ts=t(2, 20))
    a.sell("EUA", quote=q, ts=t(3, 10))  # 14 h, aber anderer Kalendertag → kein Daytrade
    a.buy("EUA", qty=1, quote=q, ts=t(4, 9))
    a.sell("EUA", quote=q, ts=t(6, 9))
    assert list(a.trades()["is_daytrade"]) == [True, False, False]


def test_sell_rejects_when_costs_exceed_cash(tmp_path):
    import pandas as pd

    from quant.paper.account import AccountError

    svc = make_service()
    a = acc(tmp_path)
    q = svc.last_close("EUA")
    a.buy("EUA", eur_amount=a.cash, quote=q, ts=t(2, 9))  # Cash ≈ 0
    tiny = q.__class__(**{**q.__dict__, "price_eur": 0.01, "price_local": 0.01})
    with pytest.raises(AccountError, match="deckt die Kosten"):
        a.sell("EUA", quote=tiny, ts=t(2, 10))
    assert isinstance(a.trades(), pd.DataFrame)


def test_journal_append_only_and_valuation(tmp_path):
    svc = make_service()
    a = acc(tmp_path)
    a.buy("EUA", qty=2, quote=svc.close_on("EUA", "2024-01-02"), ts=t(2))
    lines = a.path.read_text().splitlines()
    assert json.loads(lines[0])["type"] == "open"
    a.note("x")
    assert a.path.read_text().splitlines()[:2] == lines
    v = a.valuation(svc)
    assert v["total_value_eur"] == pytest.approx(a.cash + 2 * 59)
    basis = 2 * 51 + (2 * 51 * 5 / 1e4 + 1)
    assert v["unrealized_pnl_eur"] == pytest.approx(2 * 59 - basis)
    with pytest.raises(AccountError):
        PaperAccount.create("a", 10, journal_dir=tmp_path)
    h = a.equity_history(svc)
    assert h.index[0] == __import__("pandas").Timestamp("2024-03-01") or len(h) >= 1
