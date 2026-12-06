"""App: Helfer (ohne Streamlit) und Smoke-Tests mit streamlit.testing (ohne Netzwerk)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.app import helpers as h
from quant.paper.account import AccountError, PaperAccount
from quant.paper.prices import Quote
from quant.rules import registry
from quant.rules.bot import account_name

MAIN = Path(__file__).resolve().parents[1] / "src" / "quant" / "app" / "main.py"
PROFILE = {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 3.0}


def quote(price_eur: float = 50.0) -> Quote:
    ts = datetime(2024, 3, 1, tzinfo=UTC)
    return Quote("EUA", price_eur, "EUR", price_eur, None, ts, "close", ts)


def test_formatting():
    assert h.fmt_pct(0.1234) == "12,3 %"
    assert h.fmt_pct(0.05, signed=True) == "+5,0 %"
    assert h.fmt_pct(float("nan")) == "-"
    assert h.fmt_eur(1234.5) == "1.234,50 EUR"
    assert h.fmt_eur(None) == "-"
    assert h.fmt_num(1.5, 1) == "1,5"
    assert h.fmt_date(None) == "-"


def test_preview_buy_matches_account(tmp_path):
    univ = [{"symbol": "EUA", "currency": "EUR", "cost_profile": "p"}]
    costs = {"profiles": {"p": PROFILE}}
    q = quote()
    pv = h.preview_buy(q, PROFILE, cash=1000.0, eur_amount=200.0)
    acc = PaperAccount.create("t", 1000.0, journal_dir=tmp_path, universe=univ, costs=costs)
    ev = acc.buy("EUA", eur_amount=200.0, quote=q)
    assert pv["qty"] == pytest.approx(ev["qty"])
    assert pv["cost_eur"] == pytest.approx(ev["cost_eur"])
    assert pv["cash_after"] == pytest.approx(acc.cash)
    pv2 = h.preview_buy(q, PROFILE, cash=1000.0, qty=2.0)
    assert pv2["total_eur"] == pytest.approx(2 * 50 + 100 * 5 / 1e4 + 1.0)


def test_preview_buy_errors_and_affordability():
    q = quote()
    with pytest.raises(AccountError):
        h.preview_buy(q, PROFILE, 1000.0, eur_amount=0.5)  # Kosten decken Betrag nicht
    with pytest.raises(AccountError):
        h.preview_buy(q, PROFILE, 1000.0)
    with pytest.raises(AccountError):
        h.preview_buy(q, PROFILE, 1000.0, qty=1.5, fractional=False)
    assert not h.preview_buy(q, PROFILE, 10.0, eur_amount=200.0)["affordable"]
    assert h.preview_buy(q, PROFILE, 1000.0, eur_amount=205.0, fractional=False)["qty"] == 4


def test_preview_sell():
    q = quote(60.0)
    pv = h.preview_sell(q, PROFILE, held=2.0)
    assert pv["qty"] == 2.0 and pv["proceeds_eur"] == pytest.approx(120 - (120 * 5e-4 + 1.0))
    with pytest.raises(AccountError):
        h.preview_sell(q, PROFILE, held=2.0, qty=3.0)
    with pytest.raises(AccountError):
        h.preview_sell(q, PROFILE, held=0.0)


def test_reason_levels_and_evidence():
    assert h.build_reason("  eigener Grund ", "Momentum") == "eigener Grund"
    assert h.build_reason("", "Momentum") == "Momentum"
    assert h.criterion_level("vol_forecast_low") == "success"
    assert h.criterion_level("cost_low") == "success"
    assert h.criterion_level("mom_12_1") == "warning"
    assert h.evidence_kind("zu wenig Daten") == "info"
    assert h.evidence_kind("KI enthält 0") == "warning"
    assert h.evidence_kind("positiv belegt") == "success"
    assert h.evidence_kind("negativ belegt") == "error"


def test_journal_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv(h.JOURNAL_ENV, str(tmp_path))
    assert h.journal_dir() == tmp_path


def test_stats_display_and_overview_display():
    from quant.paper.analysis import group_stats

    df = pd.DataFrame(
        {
            "return_pct": [1.0, -2.0, 3.0],
            "pnl_eur": [1.0, -2.0, 3.0],
            "costs_eur": [0.1] * 3,
            "holding_seconds": [86400.0 * 3] * 3,
        }
    )
    gs = pd.DataFrame({"A": group_stats(df, False)}).T
    out = h.stats_display(gs, "Symbol")
    assert out.loc[0, "Evidenz"] == "zu wenig Daten"
    assert "KI Ø Rendite (95 %)" in out.columns
    ov = pd.DataFrame(
        {
            "rank": [1],
            "symbol": ["X"],
            "ret_1y": [0.1],
            "above_sma200": [True],
            "warnings": [["kurze Historie"]],
        }
    )
    d = h.overview_display(ov)
    assert d.loc[0, "Rend. 1J"] == "10,0 %" and d.loc[0, "Hinweise"] == "kurze Historie"


def test_paths_env(monkeypatch, tmp_path):
    monkeypatch.setenv(h.RULES_ENV, str(tmp_path / "r.jsonl"))
    monkeypatch.setenv(h.LEDGER_ENV, str(tmp_path / "l.jsonl"))
    monkeypatch.setenv(h.REPORTS_ENV, str(tmp_path / "rep"))
    assert h.rules_path() == tmp_path / "r.jsonl"
    assert h.ledger_path() == tmp_path / "l.jsonl"
    assert h.reports_dir() == tmp_path / "rep"
    monkeypatch.delenv(h.RULES_ENV)
    assert h.rules_path().name == "rules.jsonl" and h.rules_path().parent.name == "experiments"


def test_broker_and_sizing_helpers():
    opts = h.broker_options({"paper": {"broker_profiles": {"a": {"label": "A-Label"}, "b": {}}}})
    assert opts == {"a": "A-Label", "b": "b"}
    assert h.broker_options({}) == {"standard": "standard"}
    assert h.sizing_target(5) == 0.05 and h.sizing_target(99) == 0.15 and h.sizing_target(0) == 0.01
    assert "0,25" in h.min_order_text(400.0) and "400" in h.min_order_text(400.0)
    assert "nicht erreichbar" in h.min_order_text(None)


def test_rule_helpers(tmp_path):
    from quant.rules.spec import RuleError

    spec = h.build_spec("my-rule", "vol_1y_low", 3, 21, ["us_etf"], " SPY, QQQ ")
    assert spec.symbols == ("SPY", "QQQ")
    with pytest.raises(RuleError):
        h.build_spec("X", "vol_1y_low", 3, 21, ["us_etf"])
    path = tmp_path / "rules.jsonl"
    e1 = registry.register(spec, path, "s")
    e2 = registry.register(h.build_spec("my-rule", "sharpe_3y", 3, 21, ["us_etf"]), path, "s")
    ents = registry.list_rules(path)
    assert h.rule_options(ents) == ["keine", "my-rule@v1", "my-rule@v2"]
    assert h.rule_param("keine") is None and h.rule_param("my-rule@v2") == "my-rule@v2"
    assert h.registered_map(ents)["my-rule@v1"] == e1["registered_at"]
    assert e2["version"] == 2
    assert "vol_1y_low" in h.criterion_label("vol_1y_low") or h.criterion_label("vol_1y_low")
    assert "Momentum" in h.criterion_label("mom_12_1")
    rep = h.report_file(e1, tmp_path)
    assert h.report_status(rep) == (None, None)
    rep.parent.mkdir()
    rep.write_text("# x\n\n**Status: Kein belegter Vorteil**\n", encoding="utf-8")
    assert h.report_status(rep)[0] == "Kein belegter Vorteil"
    df = h.rules_display(ents, tmp_path)
    assert list(df["Status (letzter Bericht)"]) == ["Kein belegter Vorteil", "kein Bericht"]
    assert "Handelstage" in h.sharpe_need_text()


def test_register_and_evaluate_wiring(monkeypatch, tmp_path):
    monkeypatch.setenv(h.RULES_ENV, str(tmp_path / "rules.jsonl"))
    monkeypatch.setenv(h.LEDGER_ENV, str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv(h.REPORTS_ENV, str(tmp_path / "rep"))
    monkeypatch.setattr(h, "snapshot_or_unknown", lambda: "snap")
    seen = {}

    def fake_eval(name, version, **kw):
        seen.update(kw, name=name, version=version)
        return {"entry": registry.get(name, version, kw["registry_path"])}

    monkeypatch.setattr("quant.rules.report.evaluate_rule", fake_eval)

    class Svc:
        prices = "P"

    res = h.register_and_evaluate(
        h.build_spec("w-rule", "cost_low", 1, 5, ["us_etf"]), Svc(), [], {}
    )
    assert res["entry"]["version"] == 1 and seen["version"] == 1
    assert seen["ledger_path"] == tmp_path / "ledger.jsonl"
    assert seen["out_dir"] == tmp_path / "rep" / "rules"


def test_stats_display_missing_columns():
    gs = pd.DataFrame(
        {
            "n": [5],
            "evidence": ["zu wenig Daten"],
            "trades_needed_hit": [100],
            "missing_hit": [95],
            "trades_needed_excess": [None],
            "missing_excess": [None],
        },
        index=["A"],
    )
    out = h.stats_display(gs, "Symbol")
    assert out.loc[0, "fehlend (Treffer)"] == "95" and "fehlend (Überrendite)" not in out.columns


# -- Smoke-Tests (AppTest) ---------------------------------------------------------------
def _clear_caches():
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()


def _app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(h.JOURNAL_ENV, str(tmp_path / "journal"))
    monkeypatch.setenv(h.RULES_ENV, str(tmp_path / "rules.jsonl"))
    monkeypatch.setenv(h.LEDGER_ENV, str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv(h.REPORTS_ENV, str(tmp_path / "reports"))
    _clear_caches()
    return AppTest.from_file(str(MAIN), default_timeout=60)


def test_app_without_data_shows_message(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError("prices.parquet")

    monkeypatch.setattr("quant.data.load.load_prices", missing)
    at = _app(monkeypatch, tmp_path).run(timeout=60)
    assert not at.exception
    for page in ("Übersicht", "Paper-Konto", "Zeitreise", "Auswertung", "Regeln"):
        at.sidebar.radio[0].set_value(page).run(timeout=60)
        assert not at.exception, page
        assert any("make data" in w.value for w in at.warning), page
    at.sidebar.radio[0].set_value("Studien").run(timeout=60)
    assert not at.exception
    assert any("keine Anlageberatung" in c.value for c in at.caption)


def _synthetic_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    from quant.config import load_universe

    days = pd.bdate_range("2021-01-04", periods=800)
    rng = np.random.default_rng(1)
    frames = []
    for sym in ("SPY", "EXS1.DE", "AAPL"):
        assert sym in {u["symbol"] for u in load_universe()}
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
        frames.append(
            pd.DataFrame(
                {
                    "date": days,
                    "symbol": sym,
                    "open": c,
                    "high": c * 1.001,
                    "low": c * 0.999,
                    "close": c,
                    "adj_close": c,
                    "volume": 1e6,
                }
            )
        )
    aux = pd.DataFrame({"date": days, "symbol": "EURUSD=X", "close": 1.1})
    return pd.concat(frames, ignore_index=True), aux


def test_app_with_synthetic_data(monkeypatch, tmp_path):
    prices, aux = _synthetic_prices()
    monkeypatch.setattr("quant.data.load.load_prices", lambda *a, **k: prices)
    monkeypatch.setattr("quant.data.load.load_aux", lambda *a, **k: aux)

    def no_net(*a, **k):
        raise AssertionError("Netzwerkaufruf in der App beim Start")

    monkeypatch.setattr("quant.paper.prices.yfinance_fetcher", no_net)
    at = _app(monkeypatch, tmp_path).run(timeout=60)
    assert not at.exception
    assert len(at.dataframe) >= 1  # Top-N-Tabelle
    assert any("Evidenz" in s.value for s in at.success)
    # Konto anlegen, kaufen, auswerten
    j = tmp_path / "journal"
    PaperAccount.create("demo", 1000.0, journal_dir=j, broker_profile="zero_fee")
    spec = h.build_spec("t-rule", "vol_1y_low", 2, 21, ["us_etf"])
    entry = registry.register(spec, tmp_path / "rules.jsonl", "snap")
    rep = h.report_file(entry, tmp_path / "reports")
    rep.parent.mkdir(parents=True)
    rep.write_text("# Regel t-rule\n\n**Status: Testlauf**\n", encoding="utf-8")
    PaperAccount.create(account_name("t-rule", 1), 1000.0, journal_dir=j)
    for page in ("Paper-Konto", "Zeitreise", "Auswertung", "Regeln", "Studien"):
        at.sidebar.radio[0].set_value(page).run(timeout=60)
        assert not at.exception, page
    assert (tmp_path / "journal" / "demo.jsonl").exists()
    # Regeln: Bericht im Expander, Studien: Markdown
    at.sidebar.radio[0].set_value("Regeln").run(timeout=60)
    assert any("Testlauf" in e.label for e in at.expander)
    assert any("gesperrt" in w.value for w in at.warning)
    at.sidebar.radio[0].set_value("Studien").run(timeout=60)
    # Ergebnisdokumente sind lokal (nicht im Repo): anzeigen oder sauber „Datei fehlt" melden
    assert any("Hold-out" in m.value or "Intraday" in m.value for m in at.markdown) or any(
        "Datei fehlt" in i.value for i in at.info
    )
    # Paper-Konto: Kaufvorschau mit Breakeven
    at.sidebar.radio[0].set_value("Paper-Konto").run(timeout=60)
    assert not at.exception
    next(x for x in at.selectbox if x.label == "Konto").set_value("demo").run(timeout=60)
    assert any(m.label == "Breakeven" for m in at.metric)
    # Größe nach Risiko vorschlagen übernimmt den Betrag
    btn = next(b for b in at.button if b.label == "Größe nach Risiko vorschlagen")
    btn.click().run(timeout=120)
    assert not at.exception
    assert at.session_state["sizing_msg"][0] in ("info", "error")
    # Kauf mit Regelzuordnung
    sel = next(x for x in at.selectbox if x.label == "Gehört zu Regel")
    sel.set_value("t-rule@v1").run(timeout=60)
    next(b for b in at.button if b.label.startswith("Kauf ausführen")).click().run(timeout=60)
    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    assert PaperAccount.load("demo", journal_dir=j).events[-1].get("rule") == "t-rule@v1"
