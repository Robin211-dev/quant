"""Journal-Auswertung: beschreibend, mit Stichprobengröße und Unsicherheit.

Hinweis: Regeln aus dem Journal abzuleiten ist Selektion und hier nicht
automatisiert. Renditen im Journal (return_pct) sind in Prozent; hier intern Anteile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from quant.validation.power import n_for_hit_rate, n_for_mean

Z95 = 1.959963984540054
ALPHA = 0.05
PHASE_EXPLORATORY = "explorativ (vor Registrierung)"
PHASE_FORWARD = "vorwärts (nach Registrierung)"
PHASE_NONE = "ohne Regel"
MIN_N = 30
N_BOOT = 2000
NOTE = (
    "Hinweis: Regeln aus dem Journal abzuleiten ist Selektion (mehrere Auswertungen, "
    "Auswahl des Besten). Die Auswertung ist beschreibend und automatisiert nichts. "
    "Überrendite: Trades netto nach Kosten, Benchmark (SPY) brutto, also leicht zu Ungunsten "
    "der Trades. Teilverkäufe aus einem Verkauf sind nicht unabhängig; das n überschätzt "
    "dann die effektive Stichprobe. Gruppenintervalle (…_adj) sind Bonferroni-korrigiert über "
    "alle verglichenen Gruppen (k_compared). "
    "Bonferroni gilt je Tabelle, nicht über alle Tabellen zusammen; die benötigte "
    "Trade-Zahl nutzt den beobachteten Effekt (optimistisch, wenn dieser Zufall ist). "
    "Nur Trades in der Phase vorwärts einer vorher registrierten Regel sind ein echter Test."
)


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def bootstrap_mean_ci(
    x, n_boot: int = N_BOOT, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def _day(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return (
        t.tz_localize(None) if t.tzinfo is None else t.tz_convert("UTC").tz_localize(None)
    ).normalize()


def benchmark_window_return(bench: pd.Series, entry, exit_) -> float:
    """Rendite des Benchmarks (tägliche Renditen) für Tage d mit entry_date < d ≤ exit_date.
    Gleicher Kalendertag (Daytrade): leeres Fenster, Rendite 0."""
    e0, e1 = _day(entry), _day(exit_)
    w = bench[(bench.index > e0) & (bench.index <= e1)]
    return float((1 + w).prod() - 1)


def _evidence(n: int, ci: tuple[float, float]) -> str:
    if n < MIN_N or not np.isfinite(ci[0]):
        return "zu wenig Daten"
    if ci[0] > 0:
        return "positiv belegt"
    if ci[1] < 0:
        return "negativ belegt"
    return "KI enthält 0"


def _needed(p: float | None, effect: float, sd: float, n: int) -> dict:
    hit = None
    if p is not None and 0 < p < 1 and p != 0.5:
        hit = int(n_for_hit_rate(p))
    exc = None
    if n >= 2 and np.isfinite(effect) and effect != 0 and np.isfinite(sd) and sd > 0:
        exc = int(n_for_mean(effect, sd))
    return {
        "trades_needed_hit": hit,
        "trades_needed_excess": exc,
        "missing_hit": None if hit is None else max(0, hit - n),
        "missing_excess": None if exc is None else max(0, exc - n),
    }


def group_stats(
    df: pd.DataFrame, has_bench: bool, seed: int = 0, alpha_adj: float | None = None
) -> dict:
    n = len(df)
    if n == 0:
        return {"n": 0, "evidence": "zu wenig Daten"}
    ret = df["return_pct"].to_numpy(dtype=float) / 100
    hits = int((df["pnl_eur"] > 0).sum())
    lo, hi = wilson_interval(hits, n)
    gross = (df["pnl_eur"] + df["costs_eur"]).abs().sum()
    out = {
        "n": n,
        "hit_rate": hits / n,
        "hit_ci_low": lo,
        "hit_ci_high": hi,
        "mean_return": float(np.nanmean(ret)),
        "median_return": float(np.nanmedian(ret)),
        "pnl_sum_eur": float(df["pnl_eur"].sum()),
        "mean_holding_days": float(df["holding_seconds"].mean() / 86400),
        "cost_share": float(df["costs_eur"].sum() / gross) if gross > 0 else float("nan"),
    }
    if has_bench:
        ex = df["excess_return"].to_numpy(dtype=float)
        ci = bootstrap_mean_ci(ex, seed=seed)
        out.update(mean_excess=float(np.nanmean(ex)), excess_ci_low=ci[0], excess_ci_high=ci[1])
        out["evidence_basis"] = "mittlere Überrendite ggü. Benchmark"
        series, eff = ex, out["mean_excess"]
    else:
        ci = bootstrap_mean_ci(ret, seed=seed)
        out.update(mean_ci_low=ci[0], mean_ci_high=ci[1])
        out["evidence_basis"] = "mittlere Rendite"
        series, eff = ret, out["mean_return"]
    sd = float(np.nanstd(series, ddof=1)) if n >= 2 else float("nan")
    out.update(_needed(hits / n, eff, sd, n))
    if alpha_adj is None:
        out["evidence"] = _evidence(n, ci)
        return out
    z = float(norm.ppf(1 - alpha_adj / 2))
    wl, wh = wilson_interval(hits, n, z)
    ci_adj = bootstrap_mean_ci(series, seed=seed, alpha=alpha_adj)
    key = "excess" if has_bench else "mean"
    out.update(
        {
            "hit_ci_low_adj": wl,
            "hit_ci_high_adj": wh,
            f"{key}_ci_low_adj": ci_adj[0],
            f"{key}_ci_high_adj": ci_adj[1],
            "alpha_adj": alpha_adj,
        }
    )
    out["evidence"] = _evidence(n, ci_adj)
    return out


def _table(df: pd.DataFrame, col: str, has_bench: bool) -> pd.DataFrame:
    groups = list(df.groupby(col, sort=True))
    k = max(1, sum(1 for _, g in groups if len(g) >= 2))
    rows = {key: group_stats(g, has_bench, alpha_adj=ALPHA / k) for key, g in groups}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.attrs["k_compared"] = k
    return out


def _phase(df: pd.DataFrame, registered: dict | None) -> pd.Series:
    def utc(x) -> pd.Timestamp:
        t = pd.Timestamp(x)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

    reg = {k: utc(v) for k, v in (registered or {}).items()}
    out = []
    for rule, entry in zip(df["rule_entry"], df["entry_ts"], strict=True):
        if rule is None or (isinstance(rule, float) and np.isnan(rule)) or rule == "":
            out.append(PHASE_NONE)
        elif rule in reg and utc(entry) >= reg[rule]:
            out.append(PHASE_FORWARD)
        else:  # nicht (vorher) registriert: konservativ explorativ
            out.append(PHASE_EXPLORATORY)
    return pd.Series(out, index=df.index)


def analyze(
    trades_df: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    seed: int = 0,
    rule_registered_at: dict | None = None,
) -> dict:
    df = trades_df.copy()
    if "rule_entry" not in df.columns:
        df["rule_entry"] = None
    has_bench = benchmark_returns is not None and len(df) > 0
    if has_bench:
        df["excess_return"] = [
            r / 100 - benchmark_window_return(benchmark_returns, a, b)
            for r, a, b in zip(df["return_pct"], df["entry_ts"], df["exit_ts"], strict=True)
        ]
    overall = group_stats(df, has_bench, seed)
    by_symbol = by_reason = by_holding = by_rule = by_rule_phase = pd.DataFrame()
    if len(df):
        by_symbol = _table(df, "symbol", has_bench)
        by_reason = _table(
            df.assign(reason_entry=df["reason_entry"].replace("", "(ohne)")),
            "reason_entry",
            has_bench,
        )
        df["holding"] = np.where(df["is_daytrade"], "Daytrade", "länger")
        by_holding = _table(df, "holding", has_bench)
        has_rule = df["rule_entry"].map(lambda x: isinstance(x, str) and x != "")
        df["rule"] = np.where(has_rule, df["rule_entry"], "(ohne)")
        by_rule = _table(df, "rule", has_bench)
        if rule_registered_at is not None:
            df["phase"] = _phase(df, rule_registered_at)
            df["rule_phase"] = df["rule"] + " | " + df["phase"]
            by_rule_phase = _table(df, "rule_phase", has_bench)
    return {
        "overall": overall,
        "by_symbol": by_symbol,
        "by_reason": by_reason,
        "by_holding": by_holding,
        "by_rule": by_rule,
        "by_rule_phase": by_rule_phase,
        "k_compared": {
            n: t.attrs.get("k_compared", 0)
            for n, t in (
                ("by_symbol", by_symbol),
                ("by_reason", by_reason),
                ("by_holding", by_holding),
                ("by_rule", by_rule),
                ("by_rule_phase", by_rule_phase),
            )
        },
        "trades": df,
        "evidence": overall["evidence"],
        "note": NOTE,
    }
