"""Stichprobengrößen: Wie viele Beobachtungen braucht ein belastbarer Befund?

Einseitige Tests auf Niveau alpha mit Teststärke `power` (Normalapproximation).
"""

from __future__ import annotations

import math

from scipy.stats import norm


def _z(alpha: float, power: float) -> tuple[float, float]:
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha und power müssen in (0, 1) liegen")
    return float(norm.ppf(1 - alpha)), float(norm.ppf(power))


def n_for_hit_rate(p1: float, p0: float = 0.5, alpha: float = 0.05, power: float = 0.8) -> int:
    """Trades, um eine Trefferquote p1 von p0 zu unterscheiden (einseitig)."""
    if not (0 < p0 < 1 and 0 < p1 < 1) or p1 == p0:
        raise ValueError("0 < p0, p1 < 1 und p1 != p0")
    za, zb = _z(alpha, power)
    num = za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))
    return math.ceil((num / (p1 - p0)) ** 2)


def n_for_mean(effect: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Beobachtungen, um einen Mittelwert `effect` (> 0) bei Streuung `sd` von 0 zu trennen."""
    if effect == 0 or sd <= 0:
        raise ValueError("effect != 0 und sd > 0")
    za, zb = _z(alpha, power)
    return math.ceil(((za + zb) * sd / abs(effect)) ** 2)


def days_for_sharpe(
    sharpe_annual: float, periods_per_year: int = 252, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Handelstage, um eine annualisierte Sharpe-Ratio (bzw. Sharpe-Differenz) von 0 zu
    unterscheiden. Var(SR_hat) ≈ (1 + SR²/2)/n (Lo 2002, iid, normal)."""
    if sharpe_annual == 0:
        raise ValueError("sharpe_annual != 0")
    sr = abs(sharpe_annual) / math.sqrt(periods_per_year)
    za, zb = _z(alpha, power)
    return math.ceil(((za + zb) / sr) ** 2 * (1 + sr**2 / 2))


def days_for_sharpe_diff(
    sharpe_a_annual: float,
    sharpe_b_annual: float,
    rho: float,
    periods_per_year: int = 252,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Handelstage, um SR_a − SR_b (annualisiert) von 0 zu trennen, für zwei korrelierte
    Renditereihen (Korrelation rho). Varianz nach Jobson-Korkie/Memmel (2003):
    n·Var(SR̂_a − SR̂_b) ≈ 2(1−ρ) + ½(SR_a² + SR_b² − 2·SR_a·SR_b·ρ²), SR pro Periode."""
    a = sharpe_a_annual / math.sqrt(periods_per_year)
    b = sharpe_b_annual / math.sqrt(periods_per_year)
    if a == b:
        raise ValueError("Sharpe-Differenz ist 0")
    if not -1 <= rho <= 1:
        raise ValueError("rho in [-1, 1]")
    v = 2 * (1 - rho) + 0.5 * (a**2 + b**2 - 2 * a * b * rho**2)
    za, zb = _z(alpha, power)
    return math.ceil(((za + zb) / (a - b)) ** 2 * v)
