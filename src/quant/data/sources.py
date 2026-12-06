"""Datenquelle yfinance, Ratenbegrenzung und Retry.

Hinweis: Yahoo-"Close" ist split-, aber NICHT dividendenbereinigt; "Adj Close" ist beides.
Beide Reihen ändern sich rückwirkend (neue Splits/Dividenden). Deshalb wird jeder Abruf als
neuer, unveränderlicher Snapshot gespeichert. Alles strikt sequentiell.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
]
_RENAME = {
    "Date": "date",
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}


class EmptyDataError(ValueError):
    """Leere Antwort bzw. ungültiges Symbol: Wiederholen ist sinnlos."""


class RateLimiter:
    """Erzwingt einen Mindestabstand zwischen Aufrufen von wait()."""

    def __init__(
        self,
        min_interval: float,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


def fetch_with_retry[T](
    fn: Callable[[], T],
    max_retries: int,
    backoff_base: float,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Ruft fn auf; bei Fehler Wartezeit backoff_base*2**k, max. max_retries Wiederholungen."""
    for k in range(max_retries + 1):
        try:
            return fn()
        except EmptyDataError:
            raise
        except Exception as exc:
            if k >= max_retries:
                raise
            delay = backoff_base * 2**k
            log.warning("Abruf fehlgeschlagen (%s); neuer Versuch in %.1f s", exc, delay)
            sleep(delay)
    raise AssertionError("unerreichbar")  # pragma: no cover


def fetch_yfinance(symbol: str, start: str) -> pd.DataFrame:
    """Lädt Tageskurse inkl. Dividenden/Splits (unbereinigt, auto_adjust=False)."""
    import yfinance as yf

    raw = yf.Ticker(symbol).history(start=start, auto_adjust=False, actions=True, interval="1d")
    if raw is None or raw.empty:
        raise EmptyDataError(f"yfinance lieferte keine Daten für {symbol}")
    df = raw.copy()
    df.index.name = "Date"
    df = df.reset_index().rename(columns=_RENAME)
    dates = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    df["date"] = dates.normalize()
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = 0.0 if col in ("dividends", "stock_splits") else float("nan")
    return df[COLUMNS].reset_index(drop=True)
