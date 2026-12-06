"""Markdown-Bericht reports/overview.md."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quant.overview.ranking import CRITERIA, rank
from quant.reporting.common import fmt, md_table


def _cell(col: str, v) -> str:
    if col in ("last_date",):
        return "-" if v is None or pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")
    if col == "warnings":
        return ", ".join(v) if v else "-"
    if col == "above_sma200":
        return (
            "-" if v is None or (isinstance(v, float) and pd.isna(v)) else ("ja" if v else "nein")
        )
    if col in ("ret_1m", "ret_1y", "ret_3y", "vol_1y", "mdd_3y", "mom_12_1", "vol_forecast_ann"):
        return fmt(v, 1, pct=True)
    if col in ("sharpe_3y", "cost_roundtrip_bps", "last_close"):
        return fmt(v, 2)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return fmt(float(v), 0)
    return str(v)


COLS = [
    ("symbol", "Symbol"),
    ("name", "Name"),
    ("group", "Gruppe"),
    ("ret_1m", "Rend. 1M"),
    ("ret_1y", "Rend. 1J"),
    ("ret_3y", "Rend. 3J"),
    ("vol_1y", "Vol 1J"),
    ("sharpe_3y", "Sharpe 3J"),
    ("mdd_3y", "MDD 3J"),
    ("mom_12_1", "Mom 12-1"),
    ("above_sma200", "> SMA200"),
    ("vol_forecast_ann", "Vol-Prognose (GJR)"),
    ("cost_roundtrip_bps", "Kosten RT (bps)"),
    ("data_quality_flags", "Qualität (Warn.)"),
    ("warnings", "Hinweise"),
]


def _table(df: pd.DataFrame, with_rank: bool = False) -> list[str]:
    header = (["Rang"] if with_rank else []) + [h for _, h in COLS]
    rows = []
    for _, r in df.iterrows():
        cells = [str(int(r["rank"]))] if with_rank else []
        rows.append(cells + [_cell(c, r[c]) for c, _ in COLS])
    return md_table(header, rows)


def write_overview(
    out_path,
    overview: pd.DataFrame,
    criterion: str,
    top_n: int,
    groups: list[str] | None = None,
    exclude_high_survivorship: bool = False,
    snapshot: str | None = None,
) -> pd.DataFrame:
    """Schreibt den Bericht und gibt die Top-N-Tabelle zurück."""
    top = rank(overview, criterion, top_n, groups, exclude_high_survivorship)
    spec = CRITERIA[criterion]
    last = pd.to_datetime(overview["last_date"]).max()
    lines = [
        "# Übersicht und Ranking",
        "",
        f"- Datenstand bis: {last:%Y-%m-%d}" if pd.notna(last) else "- Datenstand: unbekannt",
        f"- Snapshot-ID: `{snapshot or 'unbekannt'}`",
        f"- Erstellt: {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC",
        "- Keine Anlageberatung. Beschreibend, keine Empfehlung.",
        "",
        "> **Was dieses Projekt gefunden hat:** Die Volatilität (Schwankungsbreite) ist "
        "besser prognostizierbar als mit naiven Schätzern: GJR-GARCH schlägt EWMA bei Aktien-ETFs, "
        "im präregistrierten Hold-out bestätigt "
        "(`docs/results/holdout-2026-12-05.md`). Die Kursrichtung ist es nicht: Trendregeln "
        "schlagen Buy-and-Hold nicht (`docs/interpretations/baselines.md`), ML hat AUC ≈ 0,5 "
        "(`docs/interpretations/ml.md`). Ein hoher Rang bei Rendite, Sharpe oder Momentum sagt "
        "deshalb nichts über künftige Rendite.",
        "",
        f"## Kriterium: {spec['label']}",
        "",
        f"- Evidenz: {spec['evidence']}",
        f"- Beleg: `{spec['evidence_ref']}`",
        "",
        f"## Top {len(top)}",
        "",
        *_table(top, with_rank=True),
        "## Alle Titel",
        "",
        *_table(overview),
        "## Spalten",
        "",
        "- Renditen: Total Return aus `adj_close` über 21 / 252 / 756 Handelstage.",
        "- Vol 1J: annualisierte Standardabweichung der Tagesrenditen (252 Tage).",
        "- Sharpe 3J: annualisiert, Zins vernachlässigt. MDD 3J: maximaler Drawdown.",
        "- Mom 12-1: Rendite von t-252 bis t-21.",
        "- > SMA200: Schlusskurs (adj.) über dem 200-Tage-Mittel.",
        "- Vol-Prognose: GJR-GARCH(1,1,1), 1-Tages-Prognose, annualisiert mit √252, "
        "Fit auf bis zu 2000 Tagesrenditen.",
        "- Kosten RT: Roundtrip in bps = 2·(halber Spread + Slippage + Fixgebühr in bps); "
        "Schätzwerte, nicht gemessen.",
        "- Qualität: Anzahl Warnbefunde der Datenqualitätsprüfung.",
        "- Hinweise: Survivorship-Bias (heutige Gewinner, Ergebnisse optimistisch), "
        "Datenqualität, kurze Historie (< 3 Jahre), fehlende Werte (-) bei zu wenig Historie.",
        "",
    ]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return top
