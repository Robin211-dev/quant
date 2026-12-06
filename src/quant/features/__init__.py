"""Kausale Features. Jede Funktion bekommt den Kursverlauf EINES Symbols
(DataFrame, DatetimeIndex aufsteigend, Spalten mind. ret, adj_close, close, volume)
und liefert eine Series mit gleichem Index. Der Wert in Zeile t darf nur Zeilen <= t
verwenden.

Neue Features MÜSSEN in REGISTRY eingetragen werden: tests/test_features_lookahead.py
prüft dann automatisch, dass sie sich nicht ändern, wenn die Zukunft abgeschnitten wird.

Nur renditebasierte oder skaleninvariante Größen (Verhältnisse innerhalb eines
Fensters), weil adjustierte Preisniveaus rückwirkend geändert werden.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame], pd.Series]


def _logret(df: pd.DataFrame) -> pd.Series:
    return np.log1p(df["ret"])


def momentum(window: int, skip: int = 0) -> FeatureFn:
    """Kumulierte Log-Rendite über [t-window+1, t-skip]."""

    def f(df: pd.DataFrame) -> pd.Series:
        lr = _logret(df)
        out = lr.rolling(window - skip, min_periods=window - skip).sum()
        return out.shift(skip) if skip else out

    return f


def realized_vol(window: int) -> FeatureFn:
    def f(df: pd.DataFrame) -> pd.Series:
        return df["ret"].rolling(window, min_periods=window).std()

    return f


def ewma_vol(lam: float = 0.94) -> FeatureFn:
    """RiskMetrics-EWMA-Volatilität (rekursiv, adjust=False → kausal)."""

    def f(df: pd.DataFrame) -> pd.Series:
        return np.sqrt((df["ret"] ** 2).ewm(alpha=1 - lam, adjust=False).mean())

    return f


def vol_ratio(short: int, long: int) -> FeatureFn:
    def f(df: pd.DataFrame) -> pd.Series:
        return realized_vol(short)(df) / realized_vol(long)(df)

    return f


def dist_to_ma(window: int) -> FeatureFn:
    """adj_close / gleitender Mittelwert - 1 (invariant gegen spätere Adjustierungen,
    da diese alle Werte bis t mit demselben Faktor multiplizieren)."""

    def f(df: pd.DataFrame) -> pd.Series:
        p = df["adj_close"]
        return p / p.rolling(window, min_periods=window).mean() - 1

    return f


def volume_z(window: int) -> FeatureFn:
    def f(df: pd.DataFrame) -> pd.Series:
        lv = np.log(df["volume"].where(df["volume"] > 0))
        m = lv.rolling(window, min_periods=window // 2).mean()
        s = lv.rolling(window, min_periods=window // 2).std()
        return (lv - m) / s

    return f


def amihud(window: int) -> FeatureFn:
    """Log der Amihud-Illiquidität: Mittel von |ret| / Dollarvolumen."""

    def f(df: pd.DataFrame) -> pd.Series:
        dv = (df["close"] * df["volume"]).where(df["volume"] > 0)
        return np.log((df["ret"].abs() / dv).rolling(window, min_periods=window // 2).mean())

    return f


REGISTRY: dict[str, FeatureFn] = {
    "mom_5": momentum(5),
    "mom_21": momentum(21),
    "mom_63": momentum(63),
    "mom_126": momentum(126),
    "mom_252_21": momentum(252, skip=21),
    "vol_21": realized_vol(21),
    "vol_63": realized_vol(63),
    "ewma_vol": ewma_vol(0.94),
    "vol_ratio_21_63": vol_ratio(21, 63),
    "dist_ma_50": dist_to_ma(50),
    "dist_ma_200": dist_to_ma(200),
    "volume_z_63": volume_z(63),
    "amihud_21": amihud(21),
}


def compute_features(df: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    names = names or list(REGISTRY)
    return pd.DataFrame({n: REGISTRY[n](df) for n in names}, index=df.index)
