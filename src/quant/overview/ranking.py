"""Übersichtstabelle und Ranking mit Evidenz-Kennzeichnung je Kriterium."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from quant.data.quality import check_symbol
from quant.overview.metrics import TD_3Y, symbol_metrics

CRITERIA: dict[str, dict] = {
    "vol_forecast_low": {
        "label": "Niedrigste erwartete Volatilität (GJR)",
        "column": "vol_forecast_ann",
        "ascending": True,
        "evidence": (
            "Teilweise belegt: GJR-Prognosen schlagen EWMA bei Aktien-ETFs "
            "(präregistrierter Hold-out, "
            "gepoolt p = 0,0013; einzeln 6 von 9 signifikant). Für Anleihen, Gold und Einzelaktien "
            "sowie für die Rangfolge selbst nicht getestet. Sagt NICHTS über Rendite."
        ),
        "evidence_ref": "docs/results/holdout-2026-12-05.md",
    },
    "sharpe_3y": {
        "label": "Höchste Sharpe 3 Jahre (historisch)",
        "column": "sharpe_3y",
        "ascending": False,
        "evidence": "Keine Prognosekraft belegt (rückblickend)",
        "evidence_ref": "docs/interpretations/baselines.md",
    },
    "mom_12_1": {
        "label": "Momentum 12-1",
        "column": "mom_12_1",
        "ascending": False,
        "evidence": "In unseren Tests ohne Vorteil (M4: AUC ≈ 0,5)",
        "evidence_ref": "docs/interpretations/ml.md",
    },
    "ret_1y": {
        "label": "Rendite 1 Jahr (historisch)",
        "column": "ret_1y",
        "ascending": False,
        "evidence": "Keine Prognosekraft belegt",
        "evidence_ref": "docs/interpretations/baselines.md",
    },
    "cost_low": {
        "label": "Niedrigste Handelskosten (Roundtrip)",
        "column": "cost_roundtrip_bps",
        "ascending": True,
        "evidence": "Sicher: Kosten sind bekannt und mindern jede Rendite",
        "evidence_ref": "config/costs.yaml",
    },
}


def cost_roundtrip_bps(profile: dict, portfolio_value_eur: float) -> float:
    """Roundtrip = 2·(half_spread + slippage) + 2·Fixgebühr in bps bei portfolio_value."""
    fee_bps = float(profile.get("fee_fixed_eur", 0.0)) / float(portfolio_value_eur) * 1e4
    side = float(profile["half_spread_bps"]) + float(profile["slippage_bps"]) + fee_bps
    return 2.0 * side


def _row(u: dict, sub: pd.DataFrame, costs_cfg: dict, quality: int | None, as_of) -> dict:
    m = symbol_metrics(sub, as_of)
    if quality is None:
        s = sub if as_of is None else sub[pd.to_datetime(sub["date"]) <= pd.Timestamp(as_of)]
        quality = sum(1 for f in check_symbol(s) if f["severity"] == "warn")
    profile = costs_cfg["profiles"][u["cost_profile"]]
    warns: list[str] = []
    if u["survivorship"] == "high":
        warns.append("Survivorship-Bias")
    if quality > 0:
        warns.append("Datenqualität")
    if m["n_obs"] <= TD_3Y:
        warns.append("kurze Historie")
    if m["vol_forecast_failed"]:
        warns.append("GJR nicht konvergiert")
    return {
        "symbol": u["symbol"],
        "name": u["name"],
        "group": u["group"],
        "currency": u["currency"],
        "survivorship": u["survivorship"],
        "cost_roundtrip_bps": cost_roundtrip_bps(profile, costs_cfg["portfolio_value_eur"]),
        **m,
        "data_quality_flags": int(quality),
        "warnings": warns,
    }


def build_overview(
    prices: pd.DataFrame,
    universe: list[dict],
    costs_cfg: dict,
    quality_counts: dict[str, int] | None = None,
    as_of=None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Eine Zeile je handelbarem Titel mit Kennzahlen (Symbole ohne Preise entfallen)."""
    groups = {str(s): g for s, g in prices.groupby("symbol")}
    items = [(u, groups[u["symbol"]]) for u in universe if u["symbol"] in groups]
    qc = quality_counts or {}
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_row)(u, sub, costs_cfg, qc.get(u["symbol"]), as_of) for u, sub in items
    )
    return pd.DataFrame(rows)


def rank(
    overview: pd.DataFrame,
    criterion: str,
    top_n: int,
    groups: list[str] | None = None,
    exclude_high_survivorship: bool = False,
) -> pd.DataFrame:
    """Sortiert nach Kriterium (NaN ans Ende) und gibt top_n Zeilen mit Spalte 'rank' zurück."""
    if criterion not in CRITERIA:
        raise ValueError(f"Unbekanntes Kriterium: {criterion}")
    df = overview
    if groups:
        df = df[df["group"].isin(groups)]
    if exclude_high_survivorship:
        df = df[df["survivorship"] != "high"]
    n = len(df)
    if not isinstance(top_n, (int, np.integer)) or isinstance(top_n, bool) or not 1 <= top_n <= n:
        raise ValueError(f"top_n muss zwischen 1 und {n} liegen (erhalten: {top_n})")
    spec = CRITERIA[criterion]
    out = df.sort_values(
        spec["column"], ascending=spec["ascending"], na_position="last", kind="stable"
    )
    out = out[out[spec["column"]].notna()].head(top_n)  # ohne Kennzahl kein Rang
    out = out.reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out
