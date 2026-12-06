"""CLI `quant rules ...` (vom Hauptprogramm verdrahtet: register_cli + dispatch)."""

from __future__ import annotations

import argparse
import logging

from quant.rules.spec import CRITERIA, DEFAULT_GROUPS, WEIGHTINGS, RuleError, RuleSpec

log = logging.getLogger("quant.rules")


def _f(x, spec: str) -> str:
    """Zahl formatieren; fehlende Werte (zu kurzer Zeitraum) als „–"."""
    try:
        import math

        return "–" if x is None or not math.isfinite(float(x)) else format(float(x), spec)
    except (TypeError, ValueError):
        return "–"


def _csv(s: str | None) -> tuple[str, ...] | None:
    if not s:
        return None
    return tuple(x.strip() for x in s.split(",") if x.strip())


def register_cli(subparsers) -> argparse.ArgumentParser:
    p = subparsers.add_parser("rules", help="Vorab festgelegte Regeln: Backtest, Bot, Vorwärtstest")
    sub = p.add_subparsers(dest="rules_cmd", required=True)
    a = sub.add_parser("add", help="Regel registrieren, Backtest und Bericht")
    a.add_argument("name")
    a.add_argument("--criterion", required=True, choices=CRITERIA)
    a.add_argument("--top", type=int, required=True, dest="top_n")
    a.add_argument("--rebalance-days", type=int, required=True)
    a.add_argument("--weighting", choices=WEIGHTINGS, default="equal")
    a.add_argument("--trend-filter", action="store_true")
    a.add_argument("--groups", default=None, help="Komma-getrennt (Default us_etf,xetra_etf)")
    a.add_argument("--symbols", default=None, help="Komma-getrennt, überschreibt --groups")
    a.add_argument("--include-high-survivorship", action="store_true")
    a.add_argument("--description", default="")
    sub.add_parser("list", help="Registrierte Regeln")
    s = sub.add_parser("show", help="Backtest-Kurzfassung und Vorwärtsstatus")
    s.add_argument("name")
    s.add_argument("--version", type=int, default=None)
    b = sub.add_parser("bot", help="Paper-Bot ausführen (idempotent je Datenstand)")
    b.add_argument("name", nargs="?")
    b.add_argument("--all", action="store_true", dest="all_rules")
    f = sub.add_parser("forward", help="Vorwärtsauswertung des Bot-Kontos")
    f.add_argument("name")
    f.add_argument("--version", type=int, default=None)
    return p


def _ctx():
    from quant.config import load_costs, load_settings, load_universe, project_root
    from quant.data.load import load_prices
    from quant.reporting.common import snapshot_id

    root = project_root()
    st = load_settings()
    return {
        "root": root,
        "settings": st,
        "prices": load_prices(include_holdout=True),
        "universe": load_universe(),
        "costs_cfg": load_costs(),
        "snapshot": snapshot_id(),
        "registry_path": root / "experiments" / "rules.jsonl",
        "ledger_path": root / st["ledger_path"],
        "out_dir": root / st["reports_dir"] / "rules",
        "cache_dir": root / ".cache" / "derived",
        "journal_dir": root / st["paper"]["journal_dir"],
    }


def _evaluate(c, name, version=None):
    from quant.rules.report import evaluate_rule

    return evaluate_rule(
        name,
        version,
        prices=c["prices"],
        universe=c["universe"],
        costs_cfg=c["costs_cfg"],
        ledger_path=c["ledger_path"],
        registry_path=c["registry_path"],
        out_dir=c["out_dir"],
        snapshot=c["snapshot"],
        cache_dir=c["cache_dir"],
    )


def _print_short(res: dict) -> None:
    bt, e = res["backtest"], res["entry"]
    m = bt.metrics
    print(f"{e['name']} v{e['version']}  {bt.start.date()} .. {bt.end.date()}")
    print(
        f"Sharpe {m['sharpe_ann']:.2f} | Rendite p.a. {m['ann_return']:.1%} | "
        f"MDD {m['max_drawdown']:.1%} | Turnover p.a. {bt.turnover_pa:.2f}"
    )
    print(
        f"vs EW B&H: Diff p.a. {res['sharpe_diff_ann']:+.2f}, p = {bt.vs_bench['p']:.4f}, "
        f"DSR {res['dsr']:.3f} (N={res['n_trials']})"
    )
    print(f"Status: {res['status']}")
    print(f"Bericht: {res['report_path']}")


def _print_forward(st: dict) -> None:
    print(
        f"Vorwärts {st['name']} v{st['version']}: {st['n_days']} Tage, "
        f"Rendite {_f(st['return'], '.2%')}, Sharpe {_f(st['sharpe'], '.2f')}, "
        f"SPY (EUR) {_f(st['bench_return'], '.2%')}, Status {st['status']}"
    )
    if st["days_needed"]:
        print(
            f"Für die beobachtete Sharpe-Differenz bräuchte es ≈ {st['days_needed']} Handelstage."
        )


def dispatch(args) -> int:
    from quant.paper.account import AccountError
    from quant.paper.prices import PriceError

    try:
        return _dispatch(args)
    except (RuleError, AccountError, PriceError, ValueError, OSError, KeyError) as exc:
        log.error("rules %s fehlgeschlagen: %s", getattr(args, "rules_cmd", "?"), exc)
        return 1


def _dispatch(args) -> int:
    from quant.rules import registry

    cmd = args.rules_cmd
    if cmd == "list":
        from quant.config import project_root

        for r in registry.list_rules(project_root() / "experiments" / "rules.jsonl"):
            s = r["spec"]
            print(
                f"{r['name']} v{r['version']}  {s['criterion']} top{s['top_n']} "
                f"/{s['rebalance_days']}d {s['weighting']} trend={s['trend_filter']}  "
                f"{r['registered_at']}  {r['spec_hash'][:10]}"
            )
        return 0
    c = _ctx()
    if cmd == "add":
        spec = RuleSpec(
            name=args.name,
            description=args.description,
            groups=_csv(args.groups) or DEFAULT_GROUPS,
            symbols=_csv(args.symbols),
            exclude_high_survivorship=not args.include_high_survivorship,
            criterion=args.criterion,
            top_n=args.top_n,
            rebalance_days=args.rebalance_days,
            weighting=args.weighting,
            trend_filter=args.trend_filter,
        )
        entry = registry.register(spec, c["registry_path"], c["snapshot"])
        print(f"Registriert: {entry['name']} v{entry['version']} ({entry['spec_hash'][:12]})")
        _print_short(_evaluate(c, entry["name"], entry["version"]))
        return 0
    if cmd == "show":
        res = _evaluate(c, args.name, args.version)
        _print_short(res)
        try:
            _print_forward(_forward(c, args.name, res["entry"]["version"]))
        except (AccountError_(), PriceError_()) as exc:
            print(f"Vorwärtsstatus: noch kein Bot-Konto ({exc})")
        return 0
    if cmd == "forward":
        _print_forward(_forward(c, args.name, args.version))
        return 0
    if cmd == "bot":
        return _bot(c, args)
    raise RuleError(f"Unbekannter Unterbefehl {cmd}")


def AccountError_():
    from quant.paper.account import AccountError

    return AccountError


def PriceError_():
    from quant.paper.prices import PriceError

    return PriceError


def _forward(c, name, version):
    from quant.paper.prices import PriceService
    from quant.rules.forward import forward_status

    svc = PriceService(prices=c["prices"])
    return forward_status(name, version, c["journal_dir"], svc, c["registry_path"])


def _bot(c, args) -> int:
    from quant.paper.prices import PriceService
    from quant.rules import registry
    from quant.rules.bot import run_bot

    if args.all_rules:
        names = sorted({r["name"] for r in registry.list_rules(c["registry_path"])})
    elif args.name:
        names = [args.name]
    else:
        raise RuleError("NAME oder --all angeben")
    svc = PriceService(prices=c["prices"])
    for n in names:
        res = run_bot(
            n,
            registry_path=c["registry_path"],
            journal_dir=c["journal_dir"],
            price_service=svc,
            prices=c["prices"],
            universe=c["universe"],
            costs_cfg=c["costs_cfg"],
            cache_dir=c["cache_dir"],
            snapshot_id=c["snapshot"],
        )
        print(
            f"{n}: {res['status']} {res['date']}, {len(res['orders'])} Orders, "
            f"{len(res['skipped'])} übersprungen, Wert {res['value_eur']:.2f} EUR"
        )
    return 0
