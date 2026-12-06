from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from paper_helpers import COSTS, UNIVERSE, make_service
from quant.paper.prices import PriceError
from quant.paper.simulate import simulate_hold


def test_close_on_and_fx():
    svc = make_service()
    q = svc.close_on("USA", "2024-01-06")  # Samstag -> Freitag 05.01. (Index 4)
    assert q.price_local == 104 and q.fx_eurusd == pytest.approx(1.14)
    assert q.price_eur == pytest.approx(104 / 1.14)
    with pytest.raises(PriceError):
        svc.close_on("USA", "2023-12-01")
    assert svc.eurusd("2024-01-03") == pytest.approx(1.12)


def test_live_quote_cache():
    now = [1_000.0]
    calls = []
    qt = datetime(2024, 3, 1, 15, 30, tzinfo=UTC)

    def fetcher(sym):
        calls.append(sym)
        return (120.0, qt) if sym == "USA" else (1.25, qt)

    svc = make_service(fetcher=fetcher, clock=lambda: now[0])
    q = svc.live_quote("USA")
    assert q.source == "live" and q.price_eur == pytest.approx(120 / 1.25)
    assert q.quote_time == qt and q.ts.timestamp() == 1000
    svc.live_quote("USA")
    assert calls == ["USA", "EURUSD=X"]  # Cache
    now[0] += 61
    svc.live_quote("USA")
    assert calls == ["USA", "EURUSD=X", "USA", "EURUSD=X"]


def test_live_quote_error_no_fallback():
    def bad(sym):
        raise OSError("offline")

    with pytest.raises(PriceError, match="offline"):
        make_service(fetcher=bad).live_quote("EUA")

    def nan(sym):
        return float("nan"), datetime.now(UTC)

    with pytest.raises(PriceError):
        make_service(fetcher=nan).live_quote("EUA")


def test_simulate_hold_handcalc():
    svc = make_service()
    # Kauf 2024-01-02 (Index 1), Verkauf 2024-01-09 (Index 6); Gleichgewicht USA/EUA, 1000 EUR
    r = simulate_hold(
        ["USA", "EUA"],
        1000,
        "2024-01-02",
        "2024-01-09",
        service=svc,
        universe=UNIVERSE,
        costs=COSTS,
    )
    fx1, fx6 = 1.11, 1.16
    # USA: adj = 0.5*close; Kauf-adj 50.5, Ende-adj 53.0 -> Faktor in USD 53/50.5, FX-Wechsel
    usa_buy_cost = 500 * 5 / 1e4 + 1
    usa_gross = (500 - usa_buy_cost) * (53.0 / 50.5) * (fx1 / fx6)
    usa_end = usa_gross - (usa_gross * 5 / 1e4 + 1)
    eua_buy_cost = usa_buy_cost
    eua_gross = (500 - eua_buy_cost) * (56 / 51)
    eua_end = eua_gross - (eua_gross * 5 / 1e4 + 1)
    assert r.end_value == pytest.approx(usa_end + eua_end)
    assert r.total_return == pytest.approx((usa_end + eua_end) / 1000 - 1)
    assert r.costs_eur == pytest.approx(
        usa_buy_cost + eua_buy_cost + (usa_gross - usa_end) + (eua_gross - eua_end)
    )
    # Benchmark SPY konstant 200 USD, nur FX und Kosten
    bgross = (1000 - (1000 * 5 / 1e4 + 1)) * (fx1 / fx6)
    bend = bgross - (bgross * 5 / 1e4 + 1)
    assert r.benchmark_end_value == pytest.approx(bend)
    assert r.values.index[0] == pd.Timestamp("2024-01-02")
    assert r.max_drawdown <= 0


def test_simulate_dates_weights_validation():
    svc = make_service()
    kw = {"service": svc, "universe": UNIVERSE, "costs": COSTS}
    with pytest.raises(ValueError):
        simulate_hold(["USA"], 100, "2024-01-05", "2024-01-05", **kw)
    with pytest.raises(PriceError):
        simulate_hold(["USA"], 100, "2025-01-01", "2025-02-01", **kw)
    with pytest.raises(ValueError):
        simulate_hold(["USA", "EUA"], 100, "2024-01-02", "2024-01-09", weights=[1], **kw)
    r = simulate_hold(
        ["EUA", "USA"], 1000, "2024-01-02", "2024-01-09", weights=[3, 1], benchmark=None, **kw
    )
    assert r.per_symbol["EUA"]["alloc_eur"] == pytest.approx(750)


def test_eur_series_starts_with_fx():
    """USD-Historie länger als FX-Reihe: Tage ohne Wechselkurs entfallen statt Abbruch."""
    import pandas as pd

    from paper_helpers import DAYS, UNIVERSE, PriceService, frame

    prices = frame("USA", [100.0 + i for i in range(10)])
    aux = pd.DataFrame({"date": DAYS[4:], "symbol": "EURUSD=X", "close": 1.25})
    svc = PriceService(
        prices=prices,
        aux=aux,
        currencies={u["symbol"]: u["currency"] for u in UNIVERSE},
    )
    s = svc.eur_series("USA")
    assert s.index[0] == DAYS[4] and len(s) == 6
    assert abs(s.iloc[0] - 104.0 / 1.25) < 1e-12
