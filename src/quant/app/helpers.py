"""Reine Hilfsfunktionen der App (ohne Streamlit, testbar)."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import pandas as pd

from quant.paper.account import AccountError, trade_cost_eur
from quant.paper.prices import Quote

DISCLAIMER = "Simulation – kein Echtgeld, keine Anlageberatung"
JOURNAL_ENV = "QUANT_APP_JOURNAL_DIR"
RULES_ENV = "QUANT_APP_RULES_PATH"
LEDGER_ENV = "QUANT_APP_LEDGER_PATH"
REPORTS_ENV = "QUANT_APP_REPORTS_DIR"
NO_RULE = "keine"
EXTRA_CRITERIA = {"vol_1y_low": "Niedrigste Volatilität 1 Jahr (historisch)"}
RULE_WARNING = (
    "Nach dem Festlegen ist die Regel gesperrt. Jede Änderung = neue Version = weiterer "
    "Versuch (zählt im Versuchszähler)."
)
RULE_EXPLAINER = (
    "Der Backtest einer Regel ist explorativ: Die Regel wurde mit Kenntnis der Vergangenheit "
    "gewählt. Nur der Vorwärtszeitraum nach der Registrierung zählt als echter Test. "
    "Belastbare Aussagen brauchen eine große Stichprobe (siehe Handelstage unten)."
)
EPS = 1e-9
REASON_SUGGESTIONS = [
    "",
    "Ranking: niedrige Vol",
    "Momentum",
    "Bauchgefühl",
    "Daytrade",
    "Sonstiges",
]
SOURCES = {"close": "Letzter Schlusskurs", "live": "Live (verzögert, Yahoo)"}
PROJECT_RESULT = (
    "**Projektergebnis:** Die Volatilität (Schwankungsbreite) ist prognostizierbar: GJR-GARCH "
    "schlägt EWMA, im präregistrierten Hold-out bestätigt. Die Kursrichtung ist es nicht: "
    "Trendregeln schlagen Buy-and-Hold nicht, ML hat AUC ≈ 0,5. Ein hoher Rang bei Rendite, "
    "Sharpe oder Momentum sagt deshalb nichts über künftige Rendite."
)
JOURNAL_NOTE = (
    "Regeln aus dem Journal abzuleiten ist Selektion (mehrere Auswertungen, Auswahl des "
    "Besten). Ab etwa 30 Trades je Gruppe werden Aussagen belastbarer; darunter sind es "
    "Anekdoten. Benchmark: SPY (in EUR-Renditen, Tageswerte)."
)
TIMETRAVEL_NOTE = (
    "Rückblickend, keine Prognose. Total Return inkl. Dividenden, Kosten bei Kauf und Verkauf. "
    "Vor 2003-12 gibt es keine EUR/USD-Reihe, USD-Titel sind dort nicht umrechenbar."
)
GOOD_CRITERIA = ("vol_forecast_low", "cost_low")


def journal_dir() -> Path:
    """Journal-Ordner; Umgebungsvariable überschreibt (Tests), sonst Einstellung."""
    env = os.environ.get(JOURNAL_ENV)
    if env:
        return Path(env)
    from quant.paper.account import default_journal_dir

    return default_journal_dir()


# -- Formatierung ---------------------------------------------------------------------
def _bad(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT


def fmt_pct(v, digits: int = 1, signed: bool = False) -> str:
    """Anteil (0.123) als '12,3 %'; fehlend als '-'."""
    if _bad(v):
        return "-"
    s = f"{float(v) * 100:{'+' if signed else ''}.{digits}f}".replace(".", ",")
    return f"{s} %"


def fmt_num(v, digits: int = 2) -> str:
    if _bad(v):
        return "-"
    return f"{float(v):.{digits}f}".replace(".", ",")


def fmt_eur(v, digits: int = 2) -> str:
    if _bad(v):
        return "-"
    return f"{float(v):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".") + " EUR"


def fmt_date(v) -> str:
    return "-" if _bad(v) else pd.Timestamp(v).strftime("%Y-%m-%d")


def fmt_bool(v) -> str:
    return "-" if _bad(v) else ("ja" if v else "nein")


_OV_COLS = [
    ("rank", "Rang", "int"),
    ("symbol", "Symbol", "str"),
    ("name", "Name", "str"),
    ("group", "Gruppe", "str"),
    ("ret_1m", "Rend. 1M", "pct"),
    ("ret_1y", "Rend. 1J", "pct"),
    ("ret_3y", "Rend. 3J", "pct"),
    ("vol_1y", "Vol 1J", "pct"),
    ("sharpe_3y", "Sharpe 3J", "num"),
    ("mdd_3y", "MDD 3J", "pct"),
    ("mom_12_1", "Mom 12-1", "pct"),
    ("above_sma200", "> SMA200", "bool"),
    ("vol_forecast_ann", "Vol-Prognose (GJR)", "pct"),
    ("cost_roundtrip_bps", "Kosten RT (bps)", "num"),
    ("data_quality_flags", "Qualität (Warn.)", "int"),
    ("warnings", "Hinweise", "list"),
]


def overview_display(df: pd.DataFrame) -> pd.DataFrame:
    """Übersicht/Ranking als formatierte Textspalten mit deutschen Überschriften."""
    out: dict[str, list[str]] = {}
    for col, label, kind in _OV_COLS:
        if col not in df.columns:
            continue
        vals = df[col].tolist()
        if kind == "pct":
            out[label] = [fmt_pct(v) for v in vals]
        elif kind == "num":
            out[label] = [fmt_num(v) for v in vals]
        elif kind == "bool":
            out[label] = [fmt_bool(v) for v in vals]
        elif kind == "int":
            out[label] = [str(int(v)) for v in vals]
        elif kind == "list":
            out[label] = [", ".join(v) if len(v) else "-" for v in vals]
        else:
            out[label] = [str(v) for v in vals]
    return pd.DataFrame(out, index=range(len(df)))


def criterion_level(criterion: str) -> str:
    """'success' für belegte/sichere Kriterien, sonst 'warning'."""
    return "success" if criterion in GOOD_CRITERIA else "warning"


# -- Paper-Trading ----------------------------------------------------------------------
def preview_buy(
    quote: Quote,
    profile: dict,
    cash: float,
    eur_amount: float | None = None,
    qty: float | None = None,
    fractional: bool = True,
) -> dict:
    """Vorschau eines Kaufs mit derselben Rechnung wie PaperAccount.buy (schreibt nichts)."""
    if (eur_amount is None) == (qty is None):
        raise AccountError("Genau eines von Betrag und Stück angeben")
    p = quote.price_eur
    if eur_amount is not None:
        if not eur_amount > 0:
            raise AccountError("Betrag muss positiv sein")
        cost = trade_cost_eur(profile, eur_amount)
        q = (eur_amount - cost) / p
        if q <= 0:
            raise AccountError("Betrag deckt die Kosten nicht")
        if not fractional:
            q = math.floor(q + EPS)
            if q < 1:
                raise AccountError("Betrag reicht nicht für eine ganze Aktie")
            cost = trade_cost_eur(profile, q * p)
    else:
        assert qty is not None
        if not qty > 0:
            raise AccountError("Menge muss positiv sein")
        if not fractional and abs(qty - round(qty)) > EPS:
            raise AccountError("Bruchstücke sind deaktiviert")
        q = float(qty)
        cost = trade_cost_eur(profile, q * p)
    total = q * p + cost
    return {
        "price_eur": p,
        "qty": q,
        "cost_eur": cost,
        "total_eur": total,
        "cash_after": cash - total,
        "affordable": total <= cash + EPS,
    }


def preview_sell(quote: Quote, profile: dict, held: float, qty: float | None = None) -> dict:
    """Vorschau eines Verkaufs (qty None = alles)."""
    if held <= EPS:
        raise AccountError("Keine Position zum Verkaufen")
    q = held if qty is None else float(qty)
    if not q > 0:
        raise AccountError("Menge muss positiv sein")
    if q > held + EPS:
        raise AccountError(f"Leerverkauf nicht erlaubt: {q:.6f} > gehalten {held:.6f}")
    q = min(q, held)
    proceeds = q * quote.price_eur
    cost = trade_cost_eur(profile, proceeds)
    return {
        "price_eur": quote.price_eur,
        "qty": q,
        "cost_eur": cost,
        "proceeds_eur": proceeds - cost,
    }


def build_reason(free_text: str, suggestion: str) -> str:
    """Freitext hat Vorrang; sonst Vorschlag."""
    t = (free_text or "").strip()
    return t if t else (suggestion or "").strip()


def positions_display(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Symbol": [r["symbol"] for r in rows],
            "Stück": [fmt_num(r["qty"], 4) for r in rows],
            "Ø Einstand": [fmt_eur(r["avg_entry_eur"]) for r in rows],
            "Kurs": [fmt_eur(r["price_eur"]) for r in rows],
            "Wert": [fmt_eur(r["market_value_eur"]) for r in rows],
            "Unrealisiert": [fmt_eur(r["unrealized_pnl_eur"]) for r in rows],
            "Quelle": [r["source"] for r in rows],
        }
    )


def trades_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return pd.DataFrame(
        {
            "Symbol": df["symbol"],
            "Kauf": [fmt_date(x) for x in df["entry_ts"]],
            "Verkauf": [fmt_date(x) for x in df["exit_ts"]],
            "Stück": [fmt_num(x, 4) for x in df["qty"]],
            "Gewinn/Verlust": [fmt_eur(x) for x in df["pnl_eur"]],
            "Rendite": [fmt_pct(x / 100, signed=True) for x in df["return_pct"]],
            "Kosten": [fmt_eur(x) for x in df["costs_eur"]],
            "Haltedauer (Tage)": [fmt_num(x / 86400, 1) for x in df["holding_seconds"]],
            "Daytrade": [fmt_bool(x) for x in df["is_daytrade"]],
            "Begründung": df["reason_entry"],
        }
    )


# -- Auswertung -------------------------------------------------------------------------
def evidence_kind(evidence: str) -> str:
    """Streamlit-Meldungsart: info | warning | success | error."""
    return {
        "zu wenig Daten": "info",
        "KI enthält 0": "warning",
        "positiv belegt": "success",
        "negativ belegt": "error",
    }.get(evidence, "info")


_EV_COLORS = {
    "info": "#dbeafe",
    "warning": "#fef3c7",
    "success": "#dcfce7",
    "error": "#fee2e2",
}


def evidence_color(evidence) -> str:
    return f"background-color: {_EV_COLORS[evidence_kind(str(evidence))]}; color: #111"


def _int_or_dash(v) -> str:
    return "-" if _bad(v) else str(int(v))


def stats_display(df: pd.DataFrame, index_label: str) -> pd.DataFrame:
    """Gruppenstatistik (analysis.group_stats je Zeile) formatiert, mit KI-Spalten."""
    if df.empty:
        return pd.DataFrame()

    def col(name, f):
        return [f(v) for v in df[name]] if name in df.columns else ["-"] * len(df)

    def ci(lo, hi):
        if lo not in df.columns:
            return ["-"] * len(df)
        return [
            "-" if _bad(a) else f"[{fmt_pct(a, signed=True)}; {fmt_pct(b, signed=True)}]"
            for a, b in zip(df[lo], df[hi], strict=True)
        ]

    out = pd.DataFrame(
        {
            index_label: [str(i) for i in df.index],
            "Trades": [int(n) for n in df["n"]],
            "Trefferquote": col("hit_rate", fmt_pct),
            "KI Treffer (95 %)": ci("hit_ci_low", "hit_ci_high"),
            "Ø Rendite": col("mean_return", lambda v: fmt_pct(v, signed=True)),
            "Ø Überrendite vs. SPY": col("mean_excess", lambda v: fmt_pct(v, signed=True)),
            "KI Überrendite (95 %)": ci("excess_ci_low", "excess_ci_high"),
            "KI Ø Rendite (95 %)": ci("mean_ci_low", "mean_ci_high"),
            "Gewinn/Verlust": col("pnl_sum_eur", fmt_eur),
            "Ø Haltedauer (Tage)": col("mean_holding_days", lambda v: fmt_num(v, 1)),
            "Kostenanteil": col("cost_share", fmt_pct),
            "Trades nötig (Treffer)": col("trades_needed_hit", _int_or_dash),
            "fehlend (Treffer)": col("missing_hit", _int_or_dash),
            "Trades nötig (Überrendite)": col("trades_needed_excess", _int_or_dash),
            "fehlend (Überrendite)": col("missing_excess", _int_or_dash),
            "Evidenz": list(df["evidence"]),
        }
    )
    # Spalten, die nur "-" enthalten (je nach Benchmark), ausblenden
    keep = [
        c for c in out.columns if c in (index_label, "Trades", "Evidenz") or set(out[c]) != {"-"}
    ]
    return out[keep]


# -- Pfade (Umgebungsvariablen für Tests, sonst Einstellungen) ----------------------------
def rules_path() -> Path:
    env = os.environ.get(RULES_ENV)
    if env:
        return Path(env)
    from quant.config import project_root

    return project_root() / "experiments" / "rules.jsonl"


def ledger_path() -> Path:
    env = os.environ.get(LEDGER_ENV)
    if env:
        return Path(env)
    from quant.config import load_settings, project_root

    return project_root() / load_settings()["ledger_path"]


def reports_dir() -> Path:
    """Berichts-Wurzel (Regelberichte liegen in <reports_dir>/rules)."""
    env = os.environ.get(REPORTS_ENV)
    if env:
        return Path(env)
    from quant.config import load_settings, project_root

    return project_root() / load_settings()["reports_dir"]


# -- Broker-Profile, Größe ----------------------------------------------------------------
def broker_options(settings: dict) -> dict[str, str]:
    """Profil-Schlüssel -> Anzeigename (aus paper.broker_profiles)."""
    bp = settings.get("paper", {}).get("broker_profiles") or {}
    out = {k: str((v or {}).get("label", k)) for k, v in bp.items()}
    return out or {"standard": "standard"}


def sizing_target(pct: float) -> float:
    """Ziel-Risiko in % (1–15) als Anteil."""
    return min(15.0, max(1.0, float(pct))) / 100


def min_order_text(min_order: float | None, target: float = 0.25) -> str:
    t = f"{target:.2f}".replace(".", ",")
    if min_order is None:
        return f"Ein Breakeven von {t} % ist wegen Spread und Slippage allein nicht erreichbar."
    return f"Mindestorder für ≤ {t} % Breakeven: {fmt_eur(min_order, 0)}"


# -- Regeln -------------------------------------------------------------------------------
def rule_label(entry: dict) -> str:
    return f"{entry['name']}@v{entry['version']}"


def rule_options(entries: list[dict]) -> list[str]:
    return [NO_RULE, *[rule_label(e) for e in entries]]


def rule_param(choice: str | None) -> str | None:
    return None if not choice or choice == NO_RULE else choice


def registered_map(entries: list[dict]) -> dict[str, str]:
    return {rule_label(e): e["registered_at"] for e in entries}


def criterion_label(key: str) -> str:
    from quant.overview.ranking import CRITERIA

    if key in CRITERIA:
        return str(CRITERIA[key]["label"])
    return EXTRA_CRITERIA.get(key, key)


def report_file(entry: dict, reports: Path | None = None) -> Path:
    base = Path(reports) if reports is not None else reports_dir()
    return base / "rules" / f"{entry['name']}-v{entry['version']}.md"


def report_status(path: Path) -> tuple[str | None, str | None]:
    """(Status, Markdown) aus dem letzten Bericht; (None, None) falls nicht vorhanden."""
    if not path.is_file():
        return None, None
    text = path.read_text(encoding="utf-8")
    m = re.search(r"\*\*Status:\s*(.+?)\*\*", text)
    return (m.group(1).strip() if m else None), text


def rules_display(entries: list[dict], reports: Path | None = None) -> pd.DataFrame:
    rows = []
    for e in entries:
        s = e["spec"]
        status, _ = report_status(report_file(e, reports))
        rows.append(
            {
                "Name": e["name"],
                "Version": e["version"],
                "Registriert": str(e["registered_at"]).replace("T", " "),
                "Kriterium": criterion_label(s["criterion"]),
                "Top-N": s["top_n"],
                "Rebalance (Tage)": s["rebalance_days"],
                "Status (letzter Bericht)": status or "kein Bericht",
            }
        )
    return pd.DataFrame(rows)


def build_spec(
    name: str,
    criterion: str,
    top_n: int,
    rebalance_days: int,
    groups,
    symbols_text: str = "",
    exclude_high_survivorship: bool = True,
    weighting: str = "equal",
    trend_filter: bool = False,
    description: str = "",
):
    """RuleSpec aus Formularwerten (wirft RuleError bei ungültigen Angaben)."""
    from quant.rules.spec import RuleSpec

    syms = tuple(x.strip() for x in (symbols_text or "").split(",") if x.strip())
    return RuleSpec(
        name=(name or "").strip(),
        description=description,
        groups=tuple(groups),
        symbols=syms or None,
        exclude_high_survivorship=exclude_high_survivorship,
        criterion=criterion,
        top_n=int(top_n),
        rebalance_days=int(rebalance_days),
        weighting=weighting,
        trend_filter=trend_filter,
    )


def snapshot_or_unknown() -> str:
    try:
        from quant.reporting.common import snapshot_id

        return snapshot_id()
    except (OSError, KeyError, ValueError):
        return "unknown"


def register_and_evaluate(spec, svc, universe, costs_cfg) -> dict:
    """Wie `quant rules add`: registrieren, dann Backtest und Bericht (dauert ~1–2 Min)."""
    from quant.config import project_root
    from quant.rules import registry
    from quant.rules.report import evaluate_rule

    snap = snapshot_or_unknown()
    entry = registry.register(spec, rules_path(), snap)
    res = evaluate_rule(
        entry["name"],
        entry["version"],
        prices=svc.prices,
        universe=universe,
        costs_cfg=costs_cfg,
        ledger_path=ledger_path(),
        registry_path=rules_path(),
        out_dir=reports_dir() / "rules",
        snapshot=snap,
        cache_dir=project_root() / ".cache" / "derived",
    )
    return res


def run_bot_for(entry: dict, svc, universe, costs_cfg) -> dict:
    """Bot-Lauf (idempotent je Datenstand) wie `quant rules bot`."""
    from quant.config import project_root
    from quant.rules.bot import run_bot

    return run_bot(
        entry["name"],
        entry["version"],
        registry_path=rules_path(),
        journal_dir=journal_dir(),
        price_service=svc,
        prices=svc.prices,
        universe=universe,
        costs_cfg=costs_cfg,
        cache_dir=project_root() / ".cache" / "derived",
        snapshot_id=snapshot_or_unknown(),
    )


def sharpe_need_text(sharpe_diff: float = 0.3) -> str:
    from quant.validation.power import days_for_sharpe

    d = days_for_sharpe(sharpe_diff)
    return (
        f"Stichprobenbedarf: Um eine Sharpe-Differenz von {fmt_num(sharpe_diff, 1)} p.a. von 0 zu "
        f"unterscheiden, braucht es ≈ {d} Handelstage (≈ {fmt_num(d / 252, 1)} Jahre)."
    )


# -- Studien ------------------------------------------------------------------------------
def results_dir() -> Path:
    from quant.config import project_root

    return project_root() / "docs" / "results"


STUDIES = {
    "Hold-out Volatilität (2026-12-05)": "holdout-2026-12-05.md",
    "Intraday gegen Overnight (2026-12-06)": "intraday-2026-12-06.md",
}
