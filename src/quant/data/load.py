"""Verarbeitete Preise laden (Hold-out standardmäßig abgeschnitten)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.config import load_settings
from quant.data.clean import default_processed_dir


def load_prices(
    include_holdout: bool = False,
    path: Path | None = None,
    holdout_start: str | None = None,
) -> pd.DataFrame:
    df = pd.read_parquet(path if path is not None else default_processed_dir() / "prices.parquet")
    if not include_holdout:
        cut = pd.Timestamp(holdout_start or load_settings()["holdout_start"])
        df = df[df["date"] < cut].reset_index(drop=True)
    return df


def wide(field: str, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pivot date x symbol."""
    if prices is None:
        prices = load_prices()
    return prices.pivot(index="date", columns="symbol", values=field).sort_index()


def load_aux(
    symbol: str | None = None,
    include_holdout: bool = True,
    path: Path | None = None,
    holdout_start: str | None = None,
) -> pd.DataFrame:
    """Hilfsreihen (Long: date, symbol, close) aus aux.parquet."""
    df = pd.read_parquet(path if path is not None else default_processed_dir() / "aux.parquet")
    if symbol is not None:
        df = df[df["symbol"] == symbol]
    if not include_holdout:
        cut = pd.Timestamp(holdout_start or load_settings()["holdout_start"])
        df = df[df["date"] < cut]
    return df.reset_index(drop=True)


def fx_eurusd(path: Path | None = None) -> pd.Series:
    """USD je 1 EUR (EURUSD=X-Schluss), Index Datum."""
    df = load_aux("EURUSD=X", path=path)
    return pd.Series(df["close"].to_numpy(), index=pd.DatetimeIndex(df["date"]), name="eurusd")


def cash_rate_daily_usd(path: Path | None = None) -> pd.Series:
    """Täglicher USD-Geldmarktsatz aus ^IRX (% p.a.): (1 + close/100)**(1/252) - 1.

    Kausal: Der Wert an t ist am Schluss t bekannt und gilt für die Rendite t -> t+1.
    """
    df = load_aux("^IRX", path=path)
    r = (1 + df["close"].to_numpy() / 100) ** (1 / 252) - 1
    return pd.Series(r, index=pd.DatetimeIndex(df["date"]), name="cash_rate_daily_usd")
