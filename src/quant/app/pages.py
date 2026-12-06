"""Seiten der App (nur Darstellung; Logik in helpers.py)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from quant.app import helpers as h
from quant.app.data import (
    NO_DATA_MSG,
    get_costs,
    get_overview,
    get_service,
    get_settings,
    get_universe,
)
from quant.overview.ranking import CRITERIA, rank
from quant.paper.account import AccountError, PaperAccount, cost_profile_for
from quant.paper.costs_view import WARN_BREAKEVEN_PCT, trade_preview
from quant.paper.prices import PriceError
from quant.paper.sizing import SizingError, suggest_amount, vol_for_symbol
from quant.rules import registry
from quant.rules.spec import CRITERIA as RULE_CRITERIA
from quant.rules.spec import WEIGHTINGS, RuleError


def _service():
    """PriceService oder None (mit verständlicher Meldung statt Traceback)."""
    try:
        return get_service()
    except (FileNotFoundError, OSError, KeyError):
        st.warning(NO_DATA_MSG)
        return None


def _name_map() -> dict[str, str]:
    return {u["symbol"]: u["name"] for u in get_universe()}


def _fmt_symbol(sym: str) -> str:
    return f"{sym} – {_name_map().get(sym, '')}"


def _symbols_with_data(svc) -> list[str]:
    have = set(svc.prices["symbol"].unique())
    return [u["symbol"] for u in get_universe() if u["symbol"] in have]


def _level(kind: str, text: str) -> None:
    {"info": st.info, "warning": st.warning, "success": st.success, "error": st.error}[kind](text)


# -- Übersicht --------------------------------------------------------------------------
def page_overview() -> None:
    st.title("Übersicht und Ranking")
    svc = _service()
    if svc is None:
        return
    ocfg = get_settings().get("overview", {})
    ov = get_overview(svc, str(svc.last_date().date()))
    keys = list(CRITERIA)
    default = str(ocfg.get("default_criterion", keys[0]))
    c1, c2 = st.columns(2)
    crit = c1.selectbox(
        "Kriterium",
        keys,
        index=keys.index(default) if default in keys else 0,
        format_func=lambda k: CRITERIA[k]["label"],
    )
    groups_all = sorted(ov["group"].unique())
    groups = c2.multiselect("Gruppen (leer = alle)", groups_all)
    no_high = st.checkbox("Titel mit Survivorship-Bias ausschließen", value=False)
    pool = ov
    if groups:
        pool = pool[pool["group"].isin(groups)]
    if no_high:
        pool = pool[pool["survivorship"] != "high"]
    if len(pool) == 0:
        st.warning("Keine Titel für diese Filter.")
        return
    top_n = int(
        st.number_input(
            "Top-N",
            min_value=1,
            max_value=len(pool),
            value=min(int(ocfg.get("default_top_n", 5)), len(pool)),
            step=1,
        )
    )
    spec = CRITERIA[crit]
    _level(
        h.criterion_level(crit),
        f"Evidenz: {spec['evidence']}  \nBeleg: `{spec['evidence_ref']}`",
    )
    st.info(h.PROJECT_RESULT)
    st.caption(f"Datenstand: {h.fmt_date(pd.to_datetime(ov['last_date']).max())}")
    top = rank(ov, crit, top_n, groups or None, no_high)
    st.subheader(f"Top {len(top)}: {spec['label']}")
    st.dataframe(h.overview_display(top), hide_index=True, width="stretch")
    with st.expander("Alle Titel"):
        allv = ov.copy()
        allv.insert(0, "rank", range(1, len(allv) + 1))
        st.dataframe(h.overview_display(allv), hide_index=True, width="stretch")


# -- Paper-Konto ------------------------------------------------------------------------
def _pick_account() -> PaperAccount | None:
    jd = h.journal_dir()
    names = PaperAccount.list_accounts(jd)
    start_cash = float(get_settings()["paper"]["start_cash_eur"])
    with st.sidebar.expander("Neues Konto anlegen", expanded=not names):
        new_name = st.text_input("Name", key="new_acc_name")
        new_cash = st.number_input("Startkapital (EUR)", min_value=1.0, value=start_cash)
        brokers = h.broker_options(get_settings())
        broker = st.selectbox("Broker-Profil", list(brokers), format_func=brokers.get)
        if st.button("Konto anlegen"):
            try:
                PaperAccount.create(
                    new_name.strip(), new_cash, journal_dir=jd, broker_profile=broker
                )
                st.success(f"Konto {new_name} angelegt.")
                st.rerun()
            except AccountError as exc:
                st.error(str(exc))
    if not names:
        st.info("Noch kein Konto vorhanden. Links ein neues Konto anlegen.")
        return None
    name = st.selectbox("Konto", names)
    try:
        return PaperAccount.load(name, journal_dir=jd)
    except (AccountError, ValueError, KeyError) as exc:
        st.error(f"Journal nicht lesbar: {exc}")
        return None


def _apply_sizing(acc: PaperAccount, svc, sym: str, target_pct: float) -> None:
    """Button-Callback: schlägt einen Betrag nach Risiko vor und übernimmt ihn ins Feld."""
    try:
        v = acc.valuation(svc)
        vol = vol_for_symbol(svc, sym)
        sg = suggest_amount(
            v["total_value_eur"], v["cash_eur"], vol, target_risk_ann=h.sizing_target(target_pct)
        )
        st.session_state["buy_eur"] = round(float(sg["amount_eur"]), 2)
        st.session_state["buy_mode"] = "Betrag (EUR)"
        st.session_state["sizing_msg"] = ("info", sg["reason"])
    except (SizingError, AccountError, PriceError, ValueError, KeyError) as exc:
        st.session_state["sizing_msg"] = ("error", str(exc))


def _rule_choice() -> str | None:
    try:
        entries = registry.list_rules(h.rules_path())
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Regel-Registry nicht lesbar: {exc}")
        entries = []
    choice = st.selectbox("Gehört zu Regel", h.rule_options(entries))
    return h.rule_param(choice)


def _breakeven_block(acc: PaperAccount, sym: str, quote, eur, qty) -> None:
    pv = trade_preview(acc, sym, quote, eur_amount=eur, qty=qty)
    c = st.columns(4)
    c[0].metric("Stück", h.fmt_num(pv["qty"], 6))
    c[1].metric("Kosten Kauf", h.fmt_eur(pv["cost_buy_eur"]))
    c[2].metric("Geschätzte Verkaufskosten", h.fmt_eur(pv["est_cost_sell_eur"]))
    c[3].metric(
        "Breakeven",
        f"{h.fmt_num(pv['breakeven_pct'], 2)} %",
        help="So viel muss der Kurs steigen, nur um Kauf und Verkauf zu decken.",
    )
    if pv["breakeven_pct"] > WARN_BREAKEVEN_PCT:
        st.warning(pv["warning"])
    st.caption(h.min_order_text(pv["min_order_eur"]))


def _trade_form(acc: PaperAccount, svc) -> None:
    st.subheader("Kauf / Verkauf")
    syms = _symbols_with_data(svc)
    side = st.radio("Aktion", ["Kauf", "Verkauf"], horizontal=True)
    sym = st.selectbox("Titel", syms, format_func=_fmt_symbol)
    src_key = st.radio("Kursquelle", list(h.SOURCES), format_func=h.SOURCES.get, horizontal=True)
    held = acc.positions().get(sym, 0.0)
    eur = qty = None
    rule = None
    sell_all = False
    if side == "Kauf":
        mode = st.radio("Eingabe", ["Betrag (EUR)", "Stück"], horizontal=True, key="buy_mode")
        if mode == "Betrag (EUR)":
            eur = st.number_input(
                "Betrag (EUR)", min_value=0.0, value=100.0, step=10.0, key="buy_eur"
            )
        else:
            qty = st.number_input("Stück", min_value=0.0, value=1.0, step=1.0, format="%.4f")
        s1, s2 = st.columns([1, 2])
        target = s1.slider("Ziel-Risiko (% p.a.)", 1, 15, 5, key="target_risk")
        s2.button(
            "Größe nach Risiko vorschlagen",
            on_click=_apply_sizing,
            args=(acc, svc, sym, target),
            help="Reduziert Risiko (Positionsgröße nach Volatilitätsprognose); "
            "sagt nichts über Rendite.",
        )
        st.caption("Reduziert Risiko, sagt nichts über Rendite.")
        msg = st.session_state.get("sizing_msg")
        if msg:
            _level(*msg)
        rule = _rule_choice()
    else:
        st.caption(f"Gehalten: {h.fmt_num(held, 4)} Stück")
        sell_all = st.checkbox("Alles verkaufen", value=True)
        if not sell_all:
            qty = st.number_input("Stück", min_value=0.0, value=min(1.0, held), format="%.4f")
    sug = st.selectbox("Begründung (Vorschlag)", h.REASON_SUGGESTIONS)
    free = st.text_input("Begründung (Freitext, hat Vorrang)")
    reason = h.build_reason(free, sug)

    # Kurs: Schlusskurs sofort, Live nur auf Knopfdruck
    quote = None
    try:
        if src_key == "close":
            quote = svc.last_close(sym)
        else:
            if st.button("Live-Kurs abrufen"):
                st.session_state["live_quote"] = svc.live_quote(sym)
            lq = st.session_state.get("live_quote")
            quote = lq if lq is not None and lq.symbol == sym else None
            if quote is None:
                st.info("Live-Kurs noch nicht abgerufen (Yahoo, verzögert).")
    except PriceError as exc:
        st.error(str(exc))
    if quote is None:
        return
    st.caption(
        f"Kurs {quote.price_local:.4f} {quote.currency} = {quote.price_eur:.4f} EUR "
        f"({quote.source}, Kurszeit {quote.quote_time:%F %T} UTC)"
    )
    try:
        profile = cost_profile_for(sym, get_universe(), get_costs())
        if side == "Kauf":
            pv = h.preview_buy(
                quote,
                profile,
                acc.cash,
                eur_amount=eur,
                qty=qty,
                fractional=bool(get_settings()["paper"]["fractional_shares"]),
            )
            st.write(
                f"Vorschau: {h.fmt_num(pv['qty'], 6)} Stück à {h.fmt_eur(pv['price_eur'], 4)}, "
                f"Kosten {h.fmt_eur(pv['cost_eur'])}, Gesamt {h.fmt_eur(pv['total_eur'])}, "
                f"Cash danach {h.fmt_eur(pv['cash_after'])}"
            )
            if not pv["affordable"]:
                st.warning("Nicht genug Cash für diesen Kauf.")
            if eur or qty:
                _breakeven_block(acc, sym, quote, eur or None, None if eur else qty)
        else:
            pv = h.preview_sell(quote, profile, held, None if sell_all else qty)
            st.write(
                f"Vorschau: {h.fmt_num(pv['qty'], 6)} Stück à {h.fmt_eur(pv['price_eur'], 4)}, "
                f"Kosten {h.fmt_eur(pv['cost_eur'])}, Erlös netto {h.fmt_eur(pv['proceeds_eur'])}"
            )
    except AccountError as exc:
        st.error(str(exc))
        return
    if st.button(f"{side} ausführen (Simulation)", type="primary"):
        try:
            if side == "Kauf":
                acc.buy(sym, eur_amount=eur, qty=qty, reason=reason, quote=quote, rule=rule)
            else:
                acc.sell(sym, "all" if sell_all else qty, reason=reason, quote=quote)
            st.session_state.pop("live_quote", None)
            st.success("Gebucht.")
            st.rerun()
        except (AccountError, PriceError) as exc:
            st.error(str(exc))


def page_account() -> None:
    st.title("Paper-Konto")
    svc = _service()
    if svc is None:
        return
    acc = _pick_account()
    if acc is None:
        return
    st.caption(f"Broker-Profil: {acc.broker_profile}")
    live = st.checkbox("Bewertung mit Live-Kursen (Netzwerk, Yahoo)", value=False)
    try:
        v = acc.valuation(svc, live=live)
    except (PriceError, AccountError) as exc:
        st.error(str(exc))
        return
    cols = st.columns(6)
    cols[0].metric("Cash", h.fmt_eur(v["cash_eur"]))
    cols[1].metric("Gesamtwert", h.fmt_eur(v["total_value_eur"]))
    cols[2].metric("Rendite", h.fmt_pct(v["return_pct"] / 100, 2, signed=True))
    cols[3].metric("Realisiert", h.fmt_eur(v["realized_pnl_eur"]))
    cols[4].metric("Unrealisiert", h.fmt_eur(v["unrealized_pnl_eur"]))
    cols[5].metric("Kosten", h.fmt_eur(v["costs_total_eur"]))
    st.subheader("Positionen")
    if v["positions"]:
        st.dataframe(h.positions_display(v["positions"]), hide_index=True)
    else:
        st.caption("Keine offenen Positionen.")
    _trade_form(acc, svc)
    st.subheader("Kontowert-Verlauf (Schlusskurse)")
    try:
        st.line_chart(acc.equity_history(svc))
    except (PriceError, KeyError, ValueError) as exc:
        st.error(f"Verlauf nicht berechenbar: {exc}")
    st.subheader("Geschlossene Trades")
    tr = acc.trades()
    if len(tr):
        st.dataframe(h.trades_display(tr), hide_index=True)
    else:
        st.caption("Noch keine abgeschlossenen Trades.")


# -- Zeitreise --------------------------------------------------------------------------
def page_timetravel() -> None:
    from quant.paper.simulate import simulate_hold

    st.title("Zeitreise")
    svc = _service()
    if svc is None:
        return
    st.info(h.TIMETRAVEL_NOTE)
    syms = _symbols_with_data(svc)
    chosen = st.multiselect("Titel", syms, format_func=_fmt_symbol)
    amount = st.number_input("Betrag (EUR)", min_value=1.0, value=1000.0, step=100.0)
    lo = pd.Timestamp(svc.prices["date"].min()).date()
    hi = svc.last_date().date()
    c1, c2 = st.columns(2)
    d_buy = c1.date_input(
        "Kaufdatum", value=max(lo, date(hi.year - 3, hi.month, 1)), min_value=lo, max_value=hi
    )
    d_sell = c2.date_input("Verkaufsdatum", value=hi, min_value=lo, max_value=hi)
    if not chosen:
        st.caption("Bitte mindestens einen Titel wählen.")
        return
    try:
        r = simulate_hold(chosen, amount, d_buy, d_sell, service=svc)
    except (ValueError, PriceError) as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("Endwert", h.fmt_eur(r.end_value))
    m[1].metric("Rendite", h.fmt_pct(r.total_return, 2, signed=True))
    m[2].metric("Max. Drawdown", h.fmt_pct(r.max_drawdown, 2))
    m[3].metric("Kosten", h.fmt_eur(r.costs_eur))
    chart = pd.DataFrame({"Auswahl": r.values})
    if r.benchmark_values is not None:
        chart["Benchmark SPY (EUR)"] = r.benchmark_values
        st.metric(
            "Benchmark SPY Endwert",
            h.fmt_eur(r.benchmark_end_value),
            h.fmt_pct(r.benchmark_return, 2, signed=True),
        )
    st.line_chart(chart)
    st.subheader("Je Titel")
    st.dataframe(
        pd.DataFrame(
            {
                "Symbol": list(r.per_symbol),
                "Kauf": [h.fmt_date(p["buy_date"]) for p in r.per_symbol.values()],
                "Verkauf": [h.fmt_date(p["sell_date"]) for p in r.per_symbol.values()],
                "Einsatz": [h.fmt_eur(p["alloc_eur"]) for p in r.per_symbol.values()],
                "Endwert brutto": [h.fmt_eur(p["gross_end_eur"]) for p in r.per_symbol.values()],
                "Kosten": [
                    h.fmt_eur(p["buy_cost_eur"] + p["sell_cost_eur"]) for p in r.per_symbol.values()
                ],
            }
        ),
        hide_index=True,
    )


# -- Auswertung -------------------------------------------------------------------------
def _show_table(title: str, df: pd.DataFrame, label: str, k: int | None = None) -> None:
    st.subheader(title)
    if df.empty:
        st.caption("(leer)")
        return
    if k is not None:
        st.caption(
            f"Verglichene Gruppen k = {k}: Intervalle sind Bonferroni-korrigiert "
            "(Evidenz-Spalte nutzt die korrigierten Intervalle)."
        )
    disp = h.stats_display(df, label)
    st.dataframe(disp.style.map(h.evidence_color, subset=["Evidenz"]), hide_index=True)


def page_analysis() -> None:
    from quant.paper.analysis import analyze

    st.title("Journal-Auswertung")
    svc = _service()
    if svc is None:
        return
    acc = _pick_account()
    if acc is None:
        return
    bench = None
    try:
        bench = svc.series("SPY", "adj_close").pct_change(fill_method=None).dropna()
    except PriceError:
        st.warning("Kein Benchmark (SPY) verfügbar; Auswertung ohne Überrendite.")
    trades = acc.trades()
    if trades.empty:
        st.info("Noch keine abgeschlossenen Trades – nichts auszuwerten.")
        st.warning(h.JOURNAL_NOTE)
        return
    try:
        reg = h.registered_map(registry.list_rules(h.rules_path()))
    except (OSError, ValueError, KeyError):
        reg = {}
    res = analyze(trades, bench, rule_registered_at=reg)
    o = res["overall"]
    _level(
        h.evidence_kind(res["evidence"]),
        f"Gesamt-Evidenz ({o.get('evidence_basis', '')}): {res['evidence']} bei {o['n']} Trades.",
    )
    m = st.columns(4)
    m[0].metric("Trades", o["n"])
    m[1].metric("Trefferquote", h.fmt_pct(o.get("hit_rate")))
    m[2].metric("Ø Rendite", h.fmt_pct(o.get("mean_return"), signed=True))
    m[3].metric("Gewinn/Verlust", h.fmt_eur(o.get("pnl_sum_eur")))
    kc = res["k_compared"]
    _show_table("Je Symbol", res["by_symbol"], "Symbol", kc["by_symbol"])
    _show_table("Je Begründung", res["by_reason"], "Begründung", kc["by_reason"])
    _show_table(
        "Haltedauer (Daytrade vs. länger)", res["by_holding"], "Haltedauer", kc["by_holding"]
    )
    _show_table("Je Regel", res["by_rule"], "Regel", kc["by_rule"])
    _show_table(
        "Je Regel und Phase (vorwärts = nach Registrierung, sonst explorativ)",
        res["by_rule_phase"],
        "Regel | Phase",
        kc["by_rule_phase"],
    )
    st.caption(
        "Spalten 'Trades nötig' und 'fehlend' zeigen, wie viele weitere Trades für eine "
        "belastbare Aussage fehlen."
    )
    st.warning(h.JOURNAL_NOTE)
    st.warning(res["note"])


# -- Regeln -----------------------------------------------------------------------------
def _criterion_keys() -> list[str]:
    return list(RULE_CRITERIA)


def _rules_list(entries: list[dict]) -> None:
    st.subheader("Registrierte Regeln")
    if not entries:
        st.caption("Noch keine Regel registriert.")
        return
    st.dataframe(h.rules_display(entries, h.reports_dir()), hide_index=True)
    for e in entries:
        status, text = h.report_status(h.report_file(e, h.reports_dir()))
        if text:
            with st.expander(f"Bericht {h.rule_label(e)} – {status or 'ohne Status'}"):
                st.markdown(text)


def _rule_form(svc) -> None:
    st.subheader("Neue Regel festlegen")
    st.warning(h.RULE_WARNING)
    groups_all = sorted({u["group"] for u in get_universe()})
    keys = _criterion_keys()
    with st.form("new_rule"):
        name = st.text_input("Name (a-z, 0-9, Bindestrich)")
        desc = st.text_input("Beschreibung")
        crit = st.selectbox("Kriterium", keys, format_func=h.criterion_label)
        c1, c2 = st.columns(2)
        top_n = c1.number_input("Top-N", min_value=1, value=3, step=1)
        reb = c2.number_input("Rebalance (Handelstage)", min_value=1, value=21, step=1)
        groups = st.multiselect(
            "Gruppen", groups_all, default=[g for g in ("us_etf", "xetra_etf") if g in groups_all]
        )
        syms = st.text_input("Symbole (optional, kommagetrennt; überschreibt Gruppen)")
        excl = st.checkbox("Titel mit hohem Survivorship-Bias ausschließen", value=True)
        weighting = st.selectbox("Gewichtung", list(WEIGHTINGS))
        trend = st.checkbox("Trendfilter (SMA200)", value=False)
        ok = st.checkbox(
            "Ich habe verstanden: Die Regel ist danach gesperrt und zählt als Versuch."
        )
        go = st.form_submit_button("Regel festlegen und auswerten", type="primary")
    if not go:
        return
    if not ok:
        st.error("Bitte die Bestätigung ankreuzen.")
        return
    try:
        spec = h.build_spec(name, crit, top_n, reb, groups, syms, excl, weighting, trend, desc)
    except RuleError as exc:
        st.error(str(exc))
        return
    try:
        with st.spinner("Backtest läuft (dauert ca. 1–2 Minuten) ..."):
            res = h.register_and_evaluate(spec, svc, get_universe(), get_costs())
    except (RuleError, AccountError, PriceError, ValueError, OSError, KeyError) as exc:
        st.error(f"Fehlgeschlagen: {exc}")
        return
    e = res["entry"]
    st.success(f"Registriert: {h.rule_label(e)}. Status: {res['status']}")
    st.info(f"Versuchszähler (DSR-Familie): N = {res['n_trials']}")
    st.markdown(res["report_path"].read_text(encoding="utf-8"))


def _forward_block(entry: dict, svc) -> None:
    from quant.rules.bot import account_name
    from quant.rules.forward import forward_status

    label = h.rule_label(entry)
    st.markdown(f"**{label}**")
    try:
        fs = forward_status(entry["name"], entry["version"], h.journal_dir(), svc, h.rules_path())
    except (AccountError, PriceError, RuleError, ValueError, KeyError, OSError) as exc:
        st.info(f"Noch kein Bot-Konto oder nicht auswertbar ({exc}).")
        fs = None
    if fs is not None:
        m = st.columns(5)
        m[0].metric("Handelstage", fs["n_days"])
        m[1].metric("Rendite", h.fmt_pct(fs["return"], 2, signed=True))
        m[2].metric("Sharpe", h.fmt_num(fs["sharpe"]))
        m[3].metric("SPY (EUR) Rendite", h.fmt_pct(fs["bench_return"], 2, signed=True))
        m[4].metric("Sharpe-Differenz", h.fmt_num(fs["sharpe_diff"]))
        st.caption(f"Status: {fs['status']}")
        if fs["days_needed"]:
            st.caption(
                f"Für die beobachtete Sharpe-Differenz bräuchte es ≈ {fs['days_needed']} "
                "Handelstage."
            )
        try:
            acc = PaperAccount.load(
                account_name(entry["name"], entry["version"]), journal_dir=h.journal_dir()
            )
            st.line_chart(acc.equity_history(svc))
        except (AccountError, PriceError, KeyError, ValueError) as exc:
            st.caption(f"Kontowert-Chart nicht verfügbar: {exc}")
    if st.button("Bot jetzt ausführen", key=f"bot_{label}"):
        try:
            with st.spinner("Bot läuft ..."):
                r = h.run_bot_for(entry, svc, get_universe(), get_costs())
            st.success(
                f"{r['status']} {r['date']}: {len(r['orders'])} Orders, "
                f"{len(r['skipped'])} übersprungen, Wert {h.fmt_eur(r['value_eur'])}"
            )
        except (AccountError, PriceError, RuleError, ValueError, KeyError, OSError) as exc:
            st.error(str(exc))


def page_rules() -> None:
    st.title("Regeln")
    st.info(h.RULE_EXPLAINER)
    st.caption(h.sharpe_need_text())
    try:
        entries = registry.list_rules(h.rules_path())
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Registry nicht lesbar: {exc}")
        return
    st.caption(f"Bisher registrierte Regelversionen (Versuche): {len(entries)}")
    _rules_list(entries)
    svc = _service()
    if svc is None:
        return
    _rule_form(svc)
    st.subheader("Vorwärtsstatus und Paper-Bot")
    if not entries:
        st.caption("Keine Regeln vorhanden.")
    for e in entries:
        _forward_block(e, svc)


# -- Studien ----------------------------------------------------------------------------
def page_studies() -> None:
    st.title("Studien")
    st.caption("Reine Anzeige abgeschlossener, präregistrierter Studien (kein Ausführen).")
    base = h.results_dir()
    for title, fname in h.STUDIES.items():
        f = base / fname
        st.header(title)
        if not f.is_file():
            st.info(f"Datei fehlt: docs/results/{fname}")
            continue
        st.markdown(f.read_text(encoding="utf-8"))
        if fname.startswith("intraday"):
            img = f.with_suffix(".png")
            if img.is_file():
                st.image(str(img))
