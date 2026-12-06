"""Kennzahlen je Symbol (kausal: nur Daten bis einschließlich as_of)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from quant.validation.metrics import max_drawdown, sharpe

TD_1M, TD_1Y, TD_3Y = 21, 252, 756
GARCH_MAX_OBS = 2000
GARCH_MIN_OBS = 500
SCALE = 100.0
NAN = float("nan")

KEYS = [
    "last_date",
    "last_close",
    "ret_1m",
    "ret_1y",
    "ret_3y",
    "vol_1y",
    "sharpe_3y",
    "mdd_3y",
    "mom_12_1",
    "above_sma200",
    "vol_forecast_ann",
    "vol_forecast_failed",
    "n_obs",
]


def gjr_vol_forecast(returns: pd.Series) -> tuple[float, bool]:
    """Annualisierte GJR-GARCH(1,1,1)-Prognose für den nächsten Handelstag.

    Rückgabe (Wert, fehlgeschlagen). Zu kurze Serie → (NaN, False); Nichtkonvergenz → (NaN, True).
    """
    r = returns.dropna().astype(float).iloc[-GARCH_MAX_OBS:]
    if len(r) < GARCH_MIN_OBS:
        return NAN, False
    try:
        am = arch_model(
            r * SCALE, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)
        if res.convergence_flag != 0:
            return NAN, True
        var = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        return NAN, True
    if not np.isfinite(var) or var <= 0:
        return NAN, True
    return float(np.sqrt(var) / SCALE * np.sqrt(252)), False


def symbol_metrics(df_symbol: pd.DataFrame, as_of=None) -> dict:
    """Kennzahlen eines Symbols (Spalten date, close, adj_close). Nur Daten <= as_of."""
    out: dict = {k: NAN for k in KEYS}
    out["last_date"] = None
    out["above_sma200"] = None
    out["vol_forecast_failed"] = False
    df = df_symbol.copy()
    df["date"] = pd.to_datetime(df["date"])
    if as_of is not None:
        df = df[df["date"] <= pd.Timestamp(as_of)]
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date")
    df = df[df["adj_close"].notna()]
    out["n_obs"] = len(df)
    if df.empty:
        return out
    adj = df["adj_close"].to_numpy(dtype=float)
    n = len(adj)
    out["last_date"] = df["date"].iloc[-1]
    out["last_close"] = float(df["close"].iloc[-1])

    def tr(k: int) -> float:
        return float(adj[-1] / adj[-1 - k] - 1) if n > k else NAN

    out["ret_1m"], out["ret_1y"], out["ret_3y"] = tr(TD_1M), tr(TD_1Y), tr(TD_3Y)
    if n > TD_1Y:
        out["mom_12_1"] = float(adj[-1 - TD_1M] / adj[-1 - TD_1Y] - 1)
    if n >= 200:
        out["above_sma200"] = bool(adj[-1] > adj[-200:].mean())
    rets = pd.Series(adj[1:] / adj[:-1] - 1, index=df["date"].iloc[1:])
    if len(rets) >= TD_1Y:
        out["vol_1y"] = float(rets.iloc[-TD_1Y:].std(ddof=1) * np.sqrt(252))
    if len(rets) >= TD_3Y:
        r3 = rets.iloc[-TD_3Y:]
        out["sharpe_3y"] = sharpe(r3, 252)
        out["mdd_3y"] = max_drawdown(r3)
    out["vol_forecast_ann"], out["vol_forecast_failed"] = gjr_vol_forecast(rets)
    return out
