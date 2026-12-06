"""Ledger-Eintrag und Markdown-Bericht zu einer Regel (Backtest = explorativ)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from quant.reporting.common import fmt, md_table
from quant.rules import registry
from quant.rules.backtest import RuleBacktest, backtest_rule
from quant.rules.spec import RuleSpec
from quant.validation.ledger import Ledger
from quant.validation.metrics import deflated_sharpe_ratio
from quant.validation.power import days_for_sharpe_diff

FAMILY = "paper_rules_v1"
BACKTEST_ID = "drift_v1"
ALPHA = 0.05
DSR_MIN = 0.95
STATUS_FLAGGED = "Historisch auffällig – jetzt nur vorwärts prüfen"
STATUS_NONE = "Kein belegter Vorteil gegenüber Buy-and-Hold"


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(x)


def evaluate_rule(
    name: str,
    version: int | None = None,
    *,
    prices,
    universe: list[dict],
    costs_cfg: dict,
    ledger_path,
    registry_path,
    out_dir,
    snapshot: str,
    portfolio_value_eur: float = 1000,
    cache_dir=None,
    garch_min_train: int = 1000,
    garch_refit: int = 21,
) -> dict:
    entry = registry.get(name, version, registry_path)
    version = entry["version"]
    spec = registry.spec_of(entry)
    bt = backtest_rule(
        spec,
        prices,
        universe,
        costs_cfg,
        portfolio_value_eur,
        cache_dir=cache_dir,
        snapshot_id=snapshot,
        garch_min_train=garch_min_train,
        garch_refit=garch_refit,
    )
    m = bt.metrics
    led = Ledger(Path(ledger_path))
    rec = led.log(
        FAMILY,
        f"{name}@v{version}",
        {
            **spec.canonical(),
            "portfolio_value_eur": portfolio_value_eur,
            "backtest": BACKTEST_ID,
        },
        {
            "sr_period": m["sr_period"],
            "n_obs": m["n_obs"],
            "sharpe_ann": m["sharpe_ann"],
            "ann_return": m["ann_return"],
            "ann_vol": m["ann_vol"],
            "max_drawdown": m["max_drawdown"],
            "turnover_pa": bt.turnover_pa,
            "cost_share": bt.cost_share,
        },
        snapshot,
        notes="explorativer Backtest vor Registrierung der Vorwärtsprüfung",
    )
    fam = dict(led.family_stats(FAMILY, snapshot))
    # N über ALLE registrierten Regelversionen (unabhängig vom Datenstand), damit ein
    # Daten-Update die Versuchszahl nicht zurücksetzt; Var(SR) über alle Ledger-Einträge.
    from quant.rules.registry import list_rules

    n_registered = len(list_rules(registry_path))
    srs = [
        r["metrics"].get("sr_period")
        for r in led.records()
        if r["family"] == FAMILY and r["metrics"].get("sr_period") is not None
    ]
    srs = [x for x in srs if math.isfinite(x)]
    fam["n_trials"] = max(int(fam["n_trials"]), n_registered)
    if len(srs) > 1:
        fam["sr_variance"] = float(np.var(srs, ddof=1))
    dsr = deflated_sharpe_ratio(
        m["sr_period"], m["n_obs"], fam["n_trials"], fam["sr_variance"], m["skew"], m["kurtosis"]
    )
    p = bt.vs_bench["p"]
    diff = (bt.vs_bench["sr_a"] - bt.vs_bench["sr_b"]) * math.sqrt(252)
    flagged = _finite(p) and p < ALPHA and diff > 0 and _finite(dsr) and dsr >= DSR_MIN
    status = STATUS_FLAGGED if flagged else STATUS_NONE
    text = render_report(entry, spec, bt, fam, dsr, diff, status, snapshot, rec["id"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}-v{version}.md"
    path.write_text(text, encoding="utf-8")
    return {
        "entry": entry,
        "backtest": bt,
        "ledger": rec,
        "n_trials": fam["n_trials"],
        "dsr": dsr,
        "sharpe_diff_ann": diff,
        "status": status,
        "report_path": path,
    }


def _row(label: str, s_metrics: dict, turnover_pa: float, cost_total: float) -> list[str]:
    return [
        label,
        fmt(s_metrics["sharpe_ann"]),
        fmt(s_metrics["ann_return"], 1, pct=True),
        fmt(s_metrics["ann_vol"], 1, pct=True),
        fmt(s_metrics["max_drawdown"], 1, pct=True),
        fmt(turnover_pa),
        fmt(cost_total, 2, pct=True),
    ]


def render_report(
    entry: dict, spec: RuleSpec, bt: RuleBacktest, fam: dict, dsr, diff, status, snapshot, exp_id
) -> str:
    L: list[str] = []
    L += [f"# Regel {spec.name} (Version {entry['version']})", "", f"**Status: {status}**", ""]
    L += ["## Spezifikation", ""]
    L += [spec.description or "(keine Beschreibung)", ""]
    L += [
        "```json",
        __import__("json").dumps(spec.canonical(), indent=2, sort_keys=True),
        "```",
        "",
        f"- Hash: `{entry['spec_hash']}`",
        f"- Registriert: {entry['registered_at']} (Datenstand `{entry['data_snapshot']}`)",
        f"- Datenstand dieser Auswertung: `{snapshot}`, Experiment {exp_id}",
        f"- Symbole: {', '.join(bt.symbols)}",
        "",
        "## Zeitraum",
        "",
        f"{bt.start.date()} bis {bt.end.date()} ({len(bt.net)} Handelstage), "
        f"Depotwert {bt.portfolio_value_eur:.0f} EUR für die Fixgebühr.",
        "",
        "## Ergebnis (netto nach Kosten)",
        "",
    ]
    rows = [_row("Regel", bt.metrics, bt.turnover_pa, float(bt.cost.sum()))]
    e = bt.bench_ew
    rows.append(
        _row("EW Buy-and-Hold", e.metrics, float(e.turnover.mean() * 252), float(e.cost.sum()))
    )
    if bt.bench_spy is not None:
        s = bt.bench_spy
        rows.append(
            _row("SPY Buy-and-Hold", s.metrics, float(s.turnover.mean() * 252), float(s.cost.sum()))
        )
    L += md_table(
        ["", "Sharpe", "Rendite p.a.", "Vol p.a.", "MDD", "Turnover p.a.", "Kosten (Summe)"], rows
    )
    L += ["## Sharpe-Differenz-Tests (Jobson-Korkie/Memmel, zweiseitig)", ""]
    t_rows = [
        [
            "Regel vs. EW Buy-and-Hold",
            fmt((bt.vs_bench["sr_a"] - bt.vs_bench["sr_b"]) * math.sqrt(252)),
            fmt(bt.vs_bench["z"]),
            fmt(bt.vs_bench["p"], 4),
        ]
    ]
    if bt.vs_spy is not None:
        t_rows.append(
            [
                "Regel vs. SPY Buy-and-Hold",
                fmt((bt.vs_spy["sr_a"] - bt.vs_spy["sr_b"]) * math.sqrt(252)),
                fmt(bt.vs_spy["z"]),
                fmt(bt.vs_spy["p"], 4),
            ]
        )
    L += md_table(["Vergleich", "Sharpe-Diff p.a.", "z", "p"], t_rows)
    L += [
        "## Mehrfachtest (DSR)",
        "",
        f"DSR = {fmt(dsr, 3)} bei N = {fam['n_trials']} bisher gezählten Regelversionen "
        f"(Familie `{FAMILY}`, Var(SR) = {fam['sr_variance']:.3g}). "
        f"Schwelle für „auffällig“: p < {ALPHA}, Differenz > 0 und DSR >= {DSR_MIN}.",
        "",
        "## Kosten",
        "",
        f"Kostenanteil am Brutto-Ertrag: {fmt(bt.cost_share, 1, pct=True)}; "
        f"{bt.n_trades} Trades (Symbol-Tage mit Umschichtung).",
        "",
        "## Stichprobe für die Vorwärtsprüfung",
        "",
    ]
    if _finite(diff) and diff != 0:
        sa = bt.vs_bench["sr_a"] * math.sqrt(252)
        sb = bt.vs_bench["sr_b"] * math.sqrt(252)
        rho = float(np.corrcoef(bt.net.to_numpy(), bt.bench_ew.net.to_numpy())[0, 1])
        yrs = days_for_sharpe_diff(sa, sb, rho) / 252
        L += [
            f"Für eine Differenz dieser Größe (Sharpe {diff:+.2f} p.a. gegenüber EW Buy-and-Hold) "
            f"bräuchte ein Vorwärtstest ≈ {yrs:.1f} Jahre (80 % Power, alpha 0,05 einseitig; "
            f"Korrelation mit dem Benchmark {rho:.2f} berücksichtigt).",
            "",
        ]
    else:
        L += ["Keine beobachtete Differenz; keine Stichprobenschätzung möglich.", ""]
    L += [
        "## Hinweise",
        "",
        "- **Explorativ:** Der Backtest liegt VOR der Registrierung, die Daten sind schon "
        "gesehen. Konfirmatorisch zählt nur der Vorwärtszeitraum im Paper-Konto.",
        "- Bestandssimulation wie der Paper-Bot: Gewichte driften, Handel nur an "
        "Rebalance-Tagen und nur ab 25 € Abweichung; Handel zum Schluss am Signaltag, Rendite "
        "ab dem Folgetag. Benchmarks sind echtes Buy-and-Hold.",
        "- Renditen in Lokalwährung (USD/EUR gemischt, keine FX-Umrechnung); kein Cash-Zins.",
        "- Survivorship: "
        + (
            "Einzelaktien mit hohem Survivorship-Bias ausgeschlossen."
            if spec.exclude_high_survivorship
            else "Titel mit hohem Survivorship-Bias enthalten, Ergebnis optimistisch."
        ),
        "- Daten inklusive Hold-out-Zeitraum bis Datenende.",
        *[f"- {n}" for n in bt.notes],
        "",
    ]
    return "\n".join(L)
