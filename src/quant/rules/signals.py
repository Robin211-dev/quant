"""Kausale Punkt-in-Zeit-Scores je Symbol (höher = besser).

Jedes Symbol wird auf seinem EIGENEN Handelskalender aus adj_close berechnet und danach
auf den Vereinigungskalender gelegt (ffill, höchstens 5 Tage). Der Wert am Tag t nutzt nur
Daten <= t (siehe tests/test_rules_signals.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.models.vol.evaluate import _garch_walk_forward
from quant.rules.spec import CRITERIA, RuleError

FFILL_LIMIT = 5
GARCH_MIN_TRAIN = 1000
GARCH_REFIT = 21


CACHE_VERSION = "gjr1"  # bei Änderung der Prognoselogik erhöhen


def adj_by_symbol(prices: pd.DataFrame, symbols: list[str]) -> dict[str, pd.Series]:
    """adj_close je Symbol auf dem eigenen Kalender (ohne NaN, ohne Duplikate)."""
    df = prices[prices["symbol"].isin(list(symbols))][["date", "symbol", "adj_close"]].dropna()
    df = df.drop_duplicates(["date", "symbol"], keep="last")
    out: dict[str, pd.Series] = {}
    for sym, g in df.groupby("symbol"):
        s = pd.Series(g["adj_close"].to_numpy(float), index=pd.DatetimeIndex(g["date"]))
        out[str(sym)] = s.sort_index()
    return out


def union_index(adj: dict[str, pd.Series]) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex([])
    for s in adj.values():
        idx = idx.union(s.index)
    return idx


def _panel(parts: dict[str, pd.Series], index, symbols: list[str]) -> pd.DataFrame:
    cols = {
        s: parts[s].reindex(index).ffill(limit=FFILL_LIMIT) if s in parts else np.nan
        for s in symbols
    }
    return pd.DataFrame(cols, index=index, columns=list(symbols)).astype(float)


def _garch_var_series(
    adj: pd.Series, symbol: str, min_train: int, refit_every: int, cache_dir, snapshot_id
) -> pd.Series:
    r = adj.pct_change().dropna()
    path = None
    if cache_dir is not None and snapshot_id is not None:
        from pathlib import Path

        d = Path(cache_dir)
        import arch

        ver = f"{CACHE_VERSION}-arch{arch.__version__}"
        name = f"rules_gjr_{symbol}_{snapshot_id}_{min_train}_{refit_every}_{len(r)}_{ver}.parquet"
        path = d / name
        if path.exists():
            return pd.read_parquet(path)["var"].rename(None)
    if len(r) <= min_train + 1:
        var = pd.Series(np.nan, index=r.index)
    else:
        # Der Walk-forward liefert Prognosen nur für Ziele innerhalb der Daten, der letzte
        # Ursprung fehlte also. Ein Platzhalter-Ziel (0, nie zum Fit genutzt) schließt die Lücke.
        ext = pd.concat([r, pd.Series([0.0], index=[r.index[-1] + pd.Timedelta(days=1)])])
        var = _garch_walk_forward(ext, 1, min_train, refit_every).iloc[:-1]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        var.rename("var").to_frame().to_parquet(path)
    return var


def var_panel(
    prices: pd.DataFrame,
    symbols: list[str],
    cache_dir=None,
    snapshot_id: str | None = None,
    min_train: int = GARCH_MIN_TRAIN,
    refit_every: int = GARCH_REFIT,
) -> pd.DataFrame:
    """GJR-Varianzprognose (Dezimal², 1 Tag) je Ursprungstag t für t+1, nur Daten <= t."""
    adj = adj_by_symbol(prices, symbols)
    idx = union_index(adj)
    parts = {
        s: _garch_var_series(a, s, min_train, refit_every, cache_dir, snapshot_id)
        for s, a in adj.items()
    }
    return _panel(parts, idx, list(symbols))


def score_panel(
    prices: pd.DataFrame,
    symbols: list[str],
    criterion: str,
    cost_bps: dict | None = None,
    cache_dir=None,
    snapshot_id: str | None = None,
    garch_min_train: int = GARCH_MIN_TRAIN,
    garch_refit: int = GARCH_REFIT,
    var: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Datum x Symbol, höher = besser (bei *_low-Kriterien Vorzeichen gedreht)."""
    if criterion not in CRITERIA:
        raise RuleError(f"Unbekanntes Kriterium {criterion!r}")
    symbols = list(symbols)
    adj = adj_by_symbol(prices, symbols)
    idx = union_index(adj)
    if criterion == "vol_forecast_low":
        v = var
        if v is None:
            v = var_panel(prices, symbols, cache_dir, snapshot_id, garch_min_train, garch_refit)
        out = -np.sqrt(252.0 * v.where(v > 0))
        return out.reindex(index=idx, columns=symbols)
    parts: dict[str, pd.Series] = {}
    for s, a in adj.items():
        r = a.pct_change()
        if criterion == "sharpe_3y":
            roll = r.rolling(756)
            sc = roll.mean() / roll.std() * np.sqrt(252)
        elif criterion == "mom_12_1":
            sc = a.shift(21) / a.shift(252) - 1
        elif criterion == "ret_1y":
            sc = a / a.shift(252) - 1
        elif criterion == "vol_1y_low":
            sc = -r.rolling(252).std() * np.sqrt(252)
        else:  # cost_low
            if cost_bps is None or s not in cost_bps:
                raise RuleError(f"cost_low braucht cost_bps für {s}")
            sc = pd.Series(-float(cost_bps[s]), index=a.index)
        parts[s] = sc.replace([np.inf, -np.inf], np.nan)
    return _panel(parts, idx, symbols)


def trend_ok(prices: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Bool-Panel adj_close > SMA200 (NaN -> False)."""
    symbols = list(symbols)
    adj = adj_by_symbol(prices, symbols)
    idx = union_index(adj)
    parts = {}
    for s, a in adj.items():
        sma = a.rolling(200).mean()
        flag = (a > sma).astype(float).where(sma.notna())
        parts[s] = flag
    return _panel(parts, idx, symbols).fillna(0.0).astype(float).eq(1.0)
