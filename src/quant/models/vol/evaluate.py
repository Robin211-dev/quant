"""Walk-forward-Volatilitätsprognosen und ihre Auswertung (M3).

Modelle (1-Tages-Varianzprognose für t+1 mit Daten bis Schluss t):
- garch:  GARCH(1,1), konstante Mitte, Normalverteilung (arch)
- gjr:    GJR-GARCH(1,1,1) (Asymmetrie/Leverage-Effekt)
- ewma:   RiskMetrics λ=0.94 (keine Schätzung, naive Referenz)
- hist21: Stichprobenvarianz der letzten 21 Tage (naive Referenz)

Parameter werden alle ``refit_every`` Tage auf einem expandierenden Fenster neu
geschätzt (nur Daten < Refit-Zeitpunkt); dazwischen läuft die Varianzrekursion mit
festen Parametern über die jeweils bis t beobachteten Renditen weiter. Kein Look-ahead:
siehe tests/test_vol_models.py.

Realisierte Varianz: r²_{t+1} (verrauschter, aber unverzerrter Proxy). Verluste:
- QLIKE = r²/h + log(h)  (Patton 2011: robust gegen verrauschten Proxy, Ranking-konsistent)
- MSE   = (r² - h)²      (ebenfalls robust, aber von Ausreißern dominiert)
Vergleich gegen EWMA per Diebold-Mariano mit Newey-West-Varianz.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

SCALE = 100.0  # arch schätzt stabiler auf Prozent-Renditen
MODELS = ("garch", "gjr", "ewma", "hist21")


def _garch_walk_forward(r: pd.Series, o: int, min_train: int, refit_every: int) -> pd.Series:
    """Varianzprognosen je Ursprung t (Index = Ursprungsdatum) für t+1."""
    y = r * SCALE
    am = arch_model(y, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="normal", rescale=False)
    n = len(y)
    out = pd.Series(np.nan, index=r.index)
    res = None
    failures = 0
    for k in range(min_train, n, refit_every):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                new = am.fit(last_obs=k, disp="off", show_warning=False)
            if new.convergence_flag == 0:
                res = new
            else:
                failures += 1
        except (ValueError, np.linalg.LinAlgError):
            failures += 1
        if res is None:
            continue
        # Ursprünge k-1 … min(k+refit_every, n)-2: Prognose für k … nächster Refit-1
        end = min(k + refit_every, n) - 1
        fc = res.forecast(horizon=1, start=k - 1, reindex=False).variance["h.1"]
        fc = fc.iloc[: end - (k - 1)]
        out.loc[fc.index] = fc.to_numpy() / SCALE**2
    out.attrs["fit_failures"] = failures
    return out


def vol_forecasts(ret: pd.Series, min_train: int = 1000, refit_every: int = 21) -> pd.DataFrame:
    # Hinweis: Defaults werden im Ledger (reporting/baselines.py) explizit mitgeloggt.
    """Prognosen ausgerichtet auf das Zieldatum t+1 (eine Zeile je Zieldatum).

    ret: einfache Tagesrenditen eines Symbols (DatetimeIndex, ohne NaN am Anfang).
    """
    r = ret.dropna().astype(float)
    if len(r) <= min_train + 1:
        raise ValueError("zu wenig Daten für Walk-forward")
    by_origin = pd.DataFrame(
        {
            "garch": _garch_walk_forward(r, 0, min_train, refit_every),
            "gjr": _garch_walk_forward(r, 1, min_train, refit_every),
            "ewma": (r**2).ewm(alpha=0.06, adjust=False).mean(),
            "hist21": r.rolling(21, min_periods=21).var(),
        }
    )
    # Ursprung t → Zieldatum t+1
    target = by_origin.shift(1)
    target["realized"] = r**2
    target = target.dropna()
    target.attrs["fit_failures"] = {
        m: by_origin[m].attrs.get("fit_failures", 0) for m in ("garch", "gjr")
    }
    return target[["realized", *MODELS]]


def qlike(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    return realized / forecast + np.log(forecast)


def mse(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    return (realized - forecast) ** 2


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int | None = None):
    """DM-Test auf d = loss_a - loss_b. Negative Statistik → a besser. Zweiseitiger p-Wert.
    Varianz nach Newey-West (Bartlett-Kern)."""
    d = (loss_a - loss_b).dropna().to_numpy()
    t = len(d)
    if t < 10 or np.allclose(d, 0):
        return float("nan"), float("nan")
    lags = lags if lags is not None else int(np.floor(4 * (t / 100) ** (2 / 9)))
    dc = d - d.mean()
    var = dc @ dc / t
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        var += 2 * w * (dc[lag:] @ dc[:-lag]) / t
    if var <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(var / t)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def vol_evaluation(fc: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    q_ref = qlike(fc["realized"], fc["ewma"])
    for m in MODELS:
        q = qlike(fc["realized"], fc[m])
        stat, p = diebold_mariano(q, q_ref) if m != "ewma" else (np.nan, np.nan)
        rows[m] = {
            "qlike": float(q.mean()),
            "mse": float(mse(fc["realized"], fc[m]).mean()),
            "dm_stat_vs_ewma": stat,
            "dm_pvalue_vs_ewma": p,
            "n_obs": len(fc),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
