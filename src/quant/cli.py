"""Kommandozeile: `quant data fetch|build`, `quant report quality|baselines|ml`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import timedelta

from quant.config import (
    load_auxiliary,
    load_settings,
    load_universe,
    project_root,
    universe_start,
)

log = logging.getLogger("quant")
CACHE_MAX_AGE = timedelta(hours=20)


def _fetch(symbols: list[str] | None, force: bool) -> int:
    from quant.data.sources import RateLimiter, fetch_with_retry, fetch_yfinance
    from quant.data.store import RawStore, _parse_ts

    settings = load_settings()
    fcfg = settings["fetch"]
    start = universe_start()
    universe = load_universe()
    wanted = [u["symbol"] for u in universe] + list(load_auxiliary())
    if symbols:
        unknown = [s for s in symbols if s not in wanted]
        if unknown:
            log.error("Unbekannte Symbole: %s", ", ".join(unknown))
            return 1
        wanted = symbols
    store = RawStore()
    limiter = RateLimiter(float(fcfg["min_interval_seconds"]))
    failed = 0
    for sym in wanted:
        last = store.latest("yfinance", sym)
        if last and not force:
            age = store.clock() - _parse_ts(last["fetched_at_utc"])
            if age < CACHE_MAX_AGE:
                log.info("%s: Snapshot %s aktuell, übersprungen", sym, last["fetched_at_utc"])
                continue
        try:
            limiter.wait()
            df = fetch_with_retry(
                lambda s=sym: fetch_yfinance(s, start),
                int(fcfg["max_retries"]),
                float(fcfg["backoff_base_seconds"]),
            )
            entry = store.write(
                df,
                "yfinance",
                sym,
                {"start": start, "auto_adjust": False, "actions": True, "interval": "1d"},
            )
            log.info("%s: %d Zeilen gespeichert (%s)", sym, entry["n_rows"], entry["path"])
        except Exception:
            failed += 1
            log.exception("%s: Abruf fehlgeschlagen", sym)
    return 1 if failed else 0


def _build() -> int:
    from quant.data.clean import build_aux, build_processed
    from quant.data.store import RawStore

    store = RawStore()
    problems = store.verify()
    if problems:
        log.error("Rohdaten-Verifikation fehlgeschlagen: %s", problems)
        return 1
    try:
        res = build_processed(store, load_universe())
    except (ValueError, RuntimeError) as exc:
        log.error("Build fehlgeschlagen: %s", exc)
        return 1
    log.info("processed gebaut, snapshot_id=%s", res["snapshot_id"])
    aux = build_aux(store, list(load_auxiliary()))
    if aux is None:
        log.warning("Keine Rohdaten für Hilfsreihen; aux.parquet nicht gebaut")
    else:
        log.info("aux gebaut, aux_snapshot_id=%s", aux["aux_snapshot_id"])
    if res["missing_symbols"]:
        log.warning("Ohne Rohdaten: %s", ", ".join(res["missing_symbols"]))
    return 0


def _report_quality() -> int:
    from quant.data.clean import default_processed_dir
    from quant.data.load import load_prices
    from quant.data.quality import check_symbol
    from quant.reporting.quality_report import write_quality_report

    settings = load_settings()
    snap_path = default_processed_dir() / "snapshot.json"
    if not snap_path.exists():
        log.error("snapshot.json fehlt; zuerst `quant data build`")
        return 1
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        log.error("snapshot.json ungültig: %s", exc)
        return 1
    try:
        prices = load_prices(include_holdout=False)
    except (ValueError, RuntimeError) as exc:
        log.error("Laden der Preise fehlgeschlagen: %s", exc)
        return 1
    findings: dict[str, list[dict]] = {}
    for sym, sub in prices.groupby("symbol"):
        findings[str(sym)] = check_symbol(sub)
    for sym, n in snap.get("duplicates_removed", {}).items():
        findings.setdefault(sym, []).append(
            {
                "check": "duplicate_dates",
                "date": None,
                "detail": f"{n} doppelte Zeilen bei der Bereinigung entfernt (letzte gewinnt)",
                "severity": "error",
            }
        )
    aux = None
    aux_findings = None
    if (default_processed_dir() / "aux.parquet").exists():
        from quant.data.load import load_aux
        from quant.data.quality import check_aux

        aux = load_aux(include_holdout=False)
        aux_findings = {str(s): check_aux(g) for s, g in aux.groupby("symbol")}
    out = project_root() / settings["reports_dir"] / "data_quality.md"
    write_quality_report(
        prices,
        load_universe(),
        findings,
        snap["snapshot_id"],
        out,
        holdout_start=str(settings["holdout_start"]),
        aux=aux,
        aux_findings=aux_findings,
    )
    log.info("Bericht geschrieben: %s", out)
    return 0


def _report_baselines() -> int:
    from quant.reporting.baselines import build_baselines_report

    settings = load_settings()
    root = project_root()
    out = root / settings["reports_dir"] / "baselines.md"
    build_baselines_report(root / settings["ledger_path"], out)
    log.info("Bericht geschrieben: %s", out)
    return 0


def _report_ml() -> int:
    from quant.reporting.ml import build_ml_report

    settings = load_settings()
    root = project_root()
    out = root / settings["reports_dir"] / "ml.md"
    build_ml_report(root / settings["ledger_path"], out)
    log.info("Bericht geschrieben: %s", out)
    return 0


def _holdout(confirm: bool) -> int:
    """Einmaliger Hold-out-Test (docs/preregistration-holdout.md)."""
    if not confirm:
        log.error("Der Hold-out-Test läuft genau einmal. Bestätigen mit: quant holdout --run-once")
        return 2
    from quant.config import load_universe
    from quant.data.load import load_prices
    from quant.reporting.common import snapshot_id
    from quant.reporting.holdout import HoldoutAlreadyUsed, run_holdout
    from quant.validation.ledger import Ledger

    settings = load_settings()
    root = project_root()
    out = root / settings["reports_dir"] / "holdout.md"
    try:
        run_holdout(
            load_prices(include_holdout=True),
            load_universe(),
            Ledger(root / settings["ledger_path"]),
            settings["holdout_start"],
            snapshot_id(),
            out,
            n_jobs=int(settings.get("n_jobs", 4)),
            interpretation_path=root / "docs/interpretations/holdout.md",
        )
    except HoldoutAlreadyUsed as exc:
        log.error("%s", exc)
        return 1
    log.info("Bericht geschrieben: %s", out)
    return 0


def _overview(top: int | None, by: str | None, groups: str | None, no_high: bool) -> int:
    from quant.config import load_costs
    from quant.data.clean import default_processed_dir
    from quant.data.load import load_prices
    from quant.overview.ranking import CRITERIA, build_overview
    from quant.overview.report import write_overview

    settings = load_settings()
    ocfg = settings.get("overview", {})
    top = top if top is not None else int(ocfg.get("default_top_n", 5))
    by = by or str(ocfg.get("default_criterion", "vol_forecast_low"))
    if by not in CRITERIA:
        log.error("Unbekanntes Kriterium %s (erlaubt: %s)", by, ", ".join(CRITERIA))
        return 1
    glist = [g.strip() for g in groups.split(",") if g.strip()] if groups else None
    try:
        prices = load_prices(include_holdout=True)
        ov = build_overview(
            prices, load_universe(), load_costs(), n_jobs=int(settings.get("n_jobs", 1))
        )
        snap_path = default_processed_dir() / "snapshot.json"
        snap = json.loads(snap_path.read_text(encoding="utf-8"))["snapshot_id"]
        out = project_root() / settings["reports_dir"] / "overview.md"
        table = write_overview(out, ov, by, top, glist, no_high, snapshot=snap)
    except (ValueError, OSError, KeyError) as exc:
        log.error("Übersicht fehlgeschlagen: %s", exc)
        return 1
    cols = ["rank", "symbol", "name", CRITERIA[by]["column"], "warnings"]
    print(f"{CRITERIA[by]['label']} | {CRITERIA[by]['evidence']}")
    print(table[cols].to_string(index=False))
    log.info("Bericht geschrieben: %s", out)
    return 0


def _paper(args) -> int:
    import pandas as pd

    from quant.paper.account import AccountError, PaperAccount
    from quant.paper.prices import PriceError, PriceService

    def tbl(df: pd.DataFrame) -> None:
        print(df.to_string(index=False) if len(df) else "(leer)")

    try:
        if args.paction == "list":
            for n in PaperAccount.list_accounts():
                print(n)
            return 0
        if args.paction == "new":
            cash = args.cash if args.cash is not None else None
            acc = PaperAccount.create(args.name, cash, broker_profile=args.broker)
            print(
                f"Konto {acc.name} eröffnet mit {acc.start_cash:.2f} EUR "
                f"(Broker-Profil {acc.broker_profile}; {acc.path})"
            )
            return 0
        acc = PaperAccount.load(args.name)
        svc = PriceService()
        if args.paction in ("buy", "sell"):
            q = svc.live_quote(args.symbol) if args.live else svc.last_close(args.symbol)
            if args.paction == "buy":
                from quant.paper.costs_view import trade_preview

                pv = trade_preview(acc, args.symbol, q, args.eur, args.qty)
                print(
                    f"Vorschau: Kosten Kauf {pv['cost_buy_eur']:.2f} + Verkauf "
                    f"{pv['est_cost_sell_eur']:.2f} = {pv['roundtrip_cost_eur']:.2f} EUR; "
                    f"Breakeven {pv['breakeven_pct']:.2f} %"
                )
                if pv["warning"]:
                    print(f"WARNUNG: {pv['warning']}")
                ev = acc.buy(args.symbol, args.eur, args.qty, args.reason, q, rule=args.rule)
            else:
                ev = acc.sell(args.symbol, args.qty, args.reason, q, rule=args.rule)
            print(
                f"{ev['type']} {ev['qty']:.6f} {ev['symbol']} @ {ev['price_eur']:.4f} EUR "
                f"({q.price_local:.4f} {q.currency}, {q.source}, "
                f"Kurszeit {q.quote_time:%F %T} UTC); "
                f"Kosten {ev['cost_eur']:.2f} EUR"
            )
        elif args.paction == "show":
            v = acc.valuation(svc, live=args.live)
            tbl(pd.DataFrame(v["positions"]))
            print(
                f"Cash {v['cash_eur']:.2f} EUR | Gesamtwert {v['total_value_eur']:.2f} EUR | "
                f"Rendite {v['return_pct']:.2f} % | realisiert {v['realized_pnl_eur']:.2f} | "
                f"unrealisiert {v['unrealized_pnl_eur']:.2f} | Kosten {v['costs_total_eur']:.2f}"
            )
        elif args.paction == "size":
            from quant.paper.sizing import SizingError, suggest_amount, vol_for_symbol

            try:
                vol = vol_for_symbol(svc, args.symbol)
            except SizingError as exc:
                log.error("%s", exc)
                return 1
            v = acc.valuation(svc)
            sg = suggest_amount(v["total_value_eur"], v["cash_eur"], vol, args.target_risk)
            print(f"Vorschlag {args.symbol}: {sg['amount_eur']:.2f} EUR\n{sg['reason']}")
        elif args.paction == "trades":
            tbl(acc.trades())
        elif args.paction == "analyze":
            from quant.paper.analysis import analyze

            bench = None
            try:
                bench = svc.series("SPY", "adj_close").pct_change(fill_method=None).dropna()
            except PriceError:
                log.warning("Kein Benchmark (SPY) verfügbar")
            from quant.rules.registry import list_rules

            reg = {
                f"{r['name']}@v{r['version']}": r["registered_at"]
                for r in list_rules(project_root() / "experiments" / "rules.jsonl")
            }
            res = analyze(acc.trades(), bench, rule_registered_at=reg)
            print("Gesamt:", {k: v for k, v in res["overall"].items()})
            for key in ("by_symbol", "by_reason", "by_holding", "by_rule"):
                print(f"\n{key} (k_compared={res['k_compared'][key]})")
                print(res[key].to_string() if len(res[key]) else "(leer)")
                need = [c for c in res[key].columns if c.startswith(("trades_needed", "missing"))]
                if need:
                    print("Stichprobe (benötigt/fehlend):")
                    print(res[key][need].to_string())
            print(f"\nEvidenz: {res['evidence']}\n{res['note']}")
    except (AccountError, PriceError) as exc:
        log.error("%s", exc)
        return 1
    return 0


def _sim(args) -> int:
    from quant.paper.prices import PriceError
    from quant.paper.simulate import simulate_hold

    try:
        r = simulate_hold(
            [s.strip() for s in args.symbols.split(",") if s.strip()],
            args.eur,
            args.date_from,
            args.date_to,
        )
    except (ValueError, PriceError) as exc:
        log.error("%s", exc)
        return 1
    print(f"Start {r.start_value:.2f} EUR -> Ende {r.end_value:.2f} EUR ({r.total_return:+.2%})")
    print(f"Max. Drawdown {r.max_drawdown:.2%} | Kosten {r.costs_eur:.2f} EUR")
    for s, p in r.per_symbol.items():
        print(
            f"  {s}: Kauf {p['buy_date']:%F}, Verkauf {p['sell_date']:%F}, "
            f"Anteil {p['alloc_eur']:.2f} EUR"
        )
    if r.benchmark_return is not None:
        print(f"Benchmark SPY (EUR): {r.benchmark_end_value:.2f} EUR ({r.benchmark_return:+.2%})")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="quant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_data = sub.add_parser("data")
    p_data.add_argument("action", choices=["fetch", "build"])
    p_data.add_argument("--symbols", default=None, help="Komma-getrennte Symbole")
    p_data.add_argument("--force", action="store_true", help="Cache ignorieren")
    p_rep = sub.add_parser("report")
    p_rep.add_argument("kind", choices=["quality", "baselines", "ml"])
    p_hold = sub.add_parser("holdout", help="einmaliger, präregistrierter Hold-out-Test")
    p_hold.add_argument("--run-once", action="store_true", help="Bestätigung (nur einmal!)")
    p_ov = sub.add_parser("overview", help="Übersicht/Ranking (beschreibend)")
    p_ov.add_argument("--top", type=int, default=None)
    p_ov.add_argument("--by", default=None, help="Kriterium")
    p_ov.add_argument("--groups", default=None, help="Komma-getrennte Gruppen")
    p_ov.add_argument("--no-high-survivorship", action="store_true")
    p_pap = sub.add_parser("paper", help="Paper-Trading (Simulation, kein Echtgeld)")
    pp = p_pap.add_subparsers(dest="paction", required=True)
    pp.add_parser("list")
    p_new = pp.add_parser("new")
    p_new.add_argument("name")
    p_new.add_argument("--cash", type=float, default=None)
    p_new.add_argument("--broker", choices=["standard", "zero_fee"], default="standard")
    for act in ("buy", "sell"):
        p_t = pp.add_parser(act)
        p_t.add_argument("name")
        p_t.add_argument("symbol")
        if act == "buy":
            g = p_t.add_mutually_exclusive_group(required=True)
            g.add_argument("--eur", type=float, default=None)
            g.add_argument("--qty", type=float, default=None)
        else:
            p_t.add_argument("--qty", type=float, default=None, help="Standard: alles")
        p_t.add_argument("--live", action="store_true", help="verzögerter Live-Kurs (Yahoo)")
        p_t.add_argument("--reason", default="")
        p_t.add_argument("--rule", default=None, help="Regel NAME@vN")
    p_sz = pp.add_parser("size", help="Positionsgröße nach Volatilitätsprognose")
    p_sz.add_argument("name")
    p_sz.add_argument("symbol")
    p_sz.add_argument("--target-risk", type=float, default=0.05)
    for act in ("show", "trades", "analyze"):
        p_t = pp.add_parser(act)
        p_t.add_argument("name")
        if act == "show":
            p_t.add_argument("--live", action="store_true")
    p_sim = sub.add_parser("sim", help="Zeitreise: Kauf an Tag X, Verkauf an Tag Y")
    p_sim.add_argument("--symbols", required=True)
    p_sim.add_argument("--eur", type=float, default=1000.0)
    p_sim.add_argument("--from", dest="date_from", required=True)
    p_sim.add_argument("--to", dest="date_to", required=True)
    from quant.reporting import intraday as _intraday
    from quant.rules import cli as _rules_cli

    _rules_cli.register_cli(sub)
    _intraday.register_cli(sub)
    args = parser.parse_args(argv)
    if args.cmd == "rules":
        return _rules_cli.dispatch(args)
    if args.cmd == "intraday":
        return _intraday.dispatch(args)
    if args.cmd == "paper":
        return _paper(args)
    if args.cmd == "sim":
        return _sim(args)
    if args.cmd == "overview":
        return _overview(args.top, args.by, args.groups, args.no_high_survivorship)
    if args.cmd == "holdout":
        return _holdout(args.run_once)
    if args.cmd == "data":
        if args.action == "fetch":
            syms = (
                [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
            )
            return _fetch(syms, args.force)
        return _build()
    if args.kind == "quality":
        return _report_quality()
    if args.kind == "baselines":
        return _report_baselines()
    return _report_ml()


if __name__ == "__main__":
    sys.exit(main())
