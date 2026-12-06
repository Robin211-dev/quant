"""Performance-Kennzahlen mit Selektionskorrektur.

Quellen (Formeln):
- PSR:  Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier".
- DSR:  Bailey & López de Prado (2014), "The Deflated Sharpe Ratio".
- PBO:  Bailey, Borwein, López de Prado & Zhu (2017), "The Probability of Backtest
        Overfitting" (CSCV).

Alle Sharpe-Ratios in PSR/DSR sind **nicht annualisiert** (pro Periode), wie in den
Originalarbeiten. ``kurtosis`` ist die Pearson-Kurtosis (Normalverteilung = 3).
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329
PERIODS_PER_YEAR = 252


def sharpe(returns, periods_per_year: int | None = None) -> float:
    """Sharpe-Ratio (Überschussrendite = Rendite, Zins vernachlässigt; ddof=1).

    periods_per_year=None → pro Periode; sonst annualisiert mit sqrt(periods).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    sr = r.mean() / sd
    return float(sr * np.sqrt(periods_per_year)) if periods_per_year else float(sr)


def probabilistic_sharpe_ratio(
    sr: float, n_obs: int, skew: float = 0.0, kurtosis: float = 3.0, sr_benchmark: float = 0.0
) -> float:
    """P(wahre SR > sr_benchmark) gegeben geschätzte SR (pro Periode)."""
    if n_obs < 2 or not np.isfinite(sr):
        return float("nan")
    denom = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Erwartetes Maximum von n_trials unabhängigen SR-Schätzungen mit wahrer SR 0
    (False-Strategy-Theorem, Bailey & López de Prado 2014)."""
    if n_trials < 1:
        raise ValueError("n_trials >= 1")
    if n_trials == 1 or sr_variance <= 0:
        return 0.0
    n = float(n_trials)
    return float(
        np.sqrt(sr_variance)
        * (
            (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
            + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))
        )
    )


def deflated_sharpe_ratio(
    sr: float,
    n_obs: int,
    n_trials: int,
    sr_variance: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """DSR = PSR gegen die unter Mehrfachtests erwartete Maximal-SR.

    sr, sr_variance: pro Periode; sr_variance = Varianz der SR über alle Versuche
    der Familie (aus dem Ledger).
    """
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    return probabilistic_sharpe_ratio(sr, n_obs, skew, kurtosis, sr_benchmark=sr0)


def sharpe_difference_test(returns_a, returns_b) -> dict[str, float]:
    """Test H0: SR_a = SR_b für zwei Renditereihen auf derselben Zeitachse.

    Jobson-Korkie in der Korrektur von Memmel (2003), Normalverteilungsannahme,
    Perioden-SR. Positive z-Statistik → a hat die höhere Sharpe. Zweiseitiger p-Wert.
    Hinweis: unter dicken Rändern eher zu liberal (Ledoit & Wolf 2008 wäre robuster).
    """
    a = np.asarray(returns_a, dtype=float)
    b = np.asarray(returns_b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    t = len(a)
    sa, sb = sharpe(a), sharpe(b)
    if t < 3 or not (np.isfinite(sa) and np.isfinite(sb)):
        return {"sr_a": sa, "sr_b": sb, "z": float("nan"), "p": float("nan")}
    rho = float(np.corrcoef(a, b)[0, 1])
    var = (2 - 2 * rho + 0.5 * (sa**2 + sb**2 - 2 * sa * sb * rho**2)) / t
    if var <= 0:
        return {"sr_a": sa, "sr_b": sb, "z": float("nan"), "p": float("nan")}
    z = (sa - sb) / np.sqrt(var)
    return {"sr_a": sa, "sr_b": sb, "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def holm_reject(pvals, alpha: float = 0.05) -> np.ndarray:
    """Holm-Bonferroni: True, wo H0 bei familienweiter Fehlerrate alpha verworfen wird."""
    p = np.asarray(pvals, dtype=float)
    p = np.where(np.isnan(p), 1.0, p)
    order = np.argsort(p)
    m = len(p)
    rej = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def return_moments(returns) -> dict[str, float]:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    return {
        "n_obs": len(r),
        "sr": sharpe(r),
        "skew": float(stats.skew(r, bias=False)) if len(r) > 2 else float("nan"),
        "kurtosis": float(stats.kurtosis(r, fisher=False, bias=False))
        if len(r) > 3
        else float("nan"),
    }


def max_drawdown(returns) -> float:
    """Maximaler Drawdown (negativ, z. B. -0.35) auf Basis einfacher Renditen."""
    r = pd.Series(np.asarray(returns, dtype=float)).fillna(0.0)
    wealth = (1 + r).cumprod()
    peak = wealth.cummax()
    return float((wealth / peak - 1).min())


def probability_of_backtest_overfitting(
    perf: np.ndarray, n_splits: int = 16, metric=None
) -> dict[str, float | np.ndarray]:
    """PBO via Combinatorially Symmetric Cross-Validation (CSCV).

    perf: Matrix [T, N] mit Periodenrenditen von N Strategievarianten (gleiche Zeitachse).
    n_splits: S (gerade); Zeilen werden in S zusammenhängende Blöcke geteilt, jede
    Kombination von S/2 Blöcken ist einmal In-Sample.
    Rückgabe: pbo, logits (λ je Kombination), n_combinations.
    """
    perf = np.asarray(perf, dtype=float)
    if perf.ndim != 2 or perf.shape[1] < 2:
        raise ValueError("perf muss [T, N] mit N >= 2 sein")
    if n_splits % 2 or n_splits < 2:
        raise ValueError("n_splits muss gerade sein")
    metric = metric or (lambda m: _col_sharpe(m))
    blocks = np.array_split(np.arange(perf.shape[0]), n_splits)
    n_strat = perf.shape[1]
    logits = []
    for is_blocks in combinations(range(n_splits), n_splits // 2):
        is_rows = np.concatenate([blocks[b] for b in is_blocks])
        oos_rows = np.concatenate([blocks[b] for b in range(n_splits) if b not in is_blocks])
        is_perf = metric(perf[is_rows])
        oos_perf = metric(perf[oos_rows])
        best = int(np.nanargmax(is_perf))
        # relativer Rang der IS-besten Strategie OOS, in (0, 1)
        rank = stats.rankdata(oos_perf)[best]
        omega = rank / (n_strat + 1)
        logits.append(np.log(omega / (1 - omega)))
    logits = np.asarray(logits)
    return {
        "pbo": float(np.mean(logits <= 0)),
        "logits": logits,
        "n_combinations": comb(n_splits, n_splits // 2),
    }


def _col_sharpe(m: np.ndarray) -> np.ndarray:
    sd = m.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, m.mean(axis=0) / sd, np.nan)


def summarize(returns, n_trials: int = 1, sr_variance: float = 0.0) -> dict[str, float]:
    """Standard-Kennzahlen für Berichte (Netto-Renditen nach Kosten erwartet)."""
    mom = return_moments(returns)
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    return {
        "n_obs": mom["n_obs"],
        "ann_return": float((1 + r).prod() ** (PERIODS_PER_YEAR / max(len(r), 1)) - 1),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)) if len(r) > 1 else np.nan,
        "sharpe_ann": sharpe(r, PERIODS_PER_YEAR),
        "sr_period": mom["sr"],
        "skew": mom["skew"],
        "kurtosis": mom["kurtosis"],
        "max_drawdown": max_drawdown(r),
        "psr_0": probabilistic_sharpe_ratio(mom["sr"], mom["n_obs"], mom["skew"], mom["kurtosis"]),
        "n_trials": n_trials,
        "dsr": deflated_sharpe_ratio(
            mom["sr"], mom["n_obs"], n_trials, sr_variance, mom["skew"], mom["kurtosis"]
        ),
    }
