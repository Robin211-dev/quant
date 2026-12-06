"""Kursdienst für Paper-Trading: letzte Schlusskurse, Live-Kurs (Yahoo, verzögert), EUR-Umrechnung.

USD-Titel: price_eur = price_usd / EURUSD (EURUSD = USD je 1 EUR). EUR-Titel ohne FX.
Der Hold-out-Zeitraum ist verbraucht und darf hier verwendet werden (Paper-Trading ist keine
Forschung). Kein Fallback: fehlende Daten oder Live-Fehler führen zu klaren Exceptions.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime

import pandas as pd

FX_SYMBOL = "EURUSD=X"

Fetcher = Callable[[str], tuple[float, datetime]]


class PriceError(RuntimeError):
    """Kein Kurs verfügbar (Daten fehlen oder Live-Abruf fehlgeschlagen)."""


@dataclass(frozen=True)
class Quote:
    symbol: str
    price_local: float
    currency: str
    price_eur: float
    fx_eurusd: float | None  # None bei EUR-Titeln
    ts: datetime  # Zeitpunkt der Abfrage (UTC)
    source: str  # "close" | "live"
    quote_time: datetime  # Zeitstempel des Kurses selbst (UTC)


def _utc(x) -> datetime:
    d = pd.Timestamp(x)
    d = d.tz_localize("UTC") if d.tzinfo is None else d.tz_convert("UTC")
    return d.to_pydatetime()


def yfinance_fetcher(symbol: str) -> tuple[float, datetime]:
    """Letzte 1-Minuten-Zeile (verzögert). Netz nur auf ausdrücklichen Wunsch (--live)."""
    import yfinance as yf

    h = yf.Ticker(symbol).history(period="1d", interval="1m")
    if h is None or h.empty:
        raise PriceError(f"Live-Kurs für {symbol}: leere Antwort")
    row = h.iloc[-1]
    price = float(row["Close"])
    if not price > 0:
        raise PriceError(f"Live-Kurs für {symbol}: ungültiger Preis {price}")
    return price, _utc(h.index[-1])


class PriceService:
    def __init__(
        self,
        prices: pd.DataFrame | None = None,
        aux: pd.DataFrame | None = None,
        fetcher: Fetcher | None = None,
        clock: Callable[[], float] = time.time,
        currencies: dict[str, str] | None = None,
        cache_seconds: float | None = None,
    ) -> None:
        self._prices = prices
        self._aux = aux
        self._fetcher = fetcher
        self._clock = clock
        self._currencies = currencies
        self._cache_seconds = cache_seconds
        self._cache: dict[str, tuple[float, tuple[float, datetime]]] = {}
        self._series: dict[tuple[str, str], pd.Series] = {}

    # -- Daten ---------------------------------------------------------------------
    @property
    def prices(self) -> pd.DataFrame:
        if self._prices is None:
            from quant.data.load import load_prices

            self._prices = load_prices(include_holdout=True)
        return self._prices

    @property
    def aux(self) -> pd.DataFrame:
        if self._aux is None:
            from quant.data.load import load_aux

            self._aux = load_aux()
        return self._aux

    def currency(self, symbol: str) -> str:
        if self._currencies is None:
            from quant.config import load_universe

            self._currencies = {u["symbol"]: u["currency"] for u in load_universe()}
        try:
            return self._currencies[symbol]
        except KeyError:
            raise PriceError(f"Unbekanntes Symbol (nicht im Universum): {symbol}") from None

    @property
    def cache_seconds(self) -> float:
        if self._cache_seconds is None:
            from quant.config import load_settings

            self._cache_seconds = float(load_settings()["paper"]["live_quote_cache_seconds"])
        return self._cache_seconds

    def series(self, symbol: str, field: str = "close") -> pd.Series:
        """Spalte eines handelbaren Symbols, Index Datum (sortiert, ohne NaN)."""
        key = (symbol, field)
        if key not in self._series:
            df = self.prices
            sub = df[df["symbol"] == symbol].sort_values("date")
            if sub.empty:
                raise PriceError(f"Keine Preise für {symbol}")
            s = pd.Series(sub[field].to_numpy(), index=pd.DatetimeIndex(sub["date"])).dropna()
            self._series[key] = s
        return self._series[key]

    def fx_series(self) -> pd.Series:
        key = (FX_SYMBOL, "close")
        if key not in self._series:
            a = self.aux
            sub = a[a["symbol"] == FX_SYMBOL].sort_values("date")
            if sub.empty:
                raise PriceError(f"Keine Hilfsreihe {FX_SYMBOL} (zuerst data fetch/build)")
            self._series[key] = pd.Series(
                sub["close"].to_numpy(), index=pd.DatetimeIndex(sub["date"])
            ).dropna()
        return self._series[key]

    def eur_series(self, symbol: str, field: str = "close") -> pd.Series:
        """Kurs in EUR je Handelstag des Titels (USD: / EURUSD des letzten Tages ≤ Datum)."""
        s = self.series(symbol, field)
        if self.currency(symbol) == "EUR":
            return s
        fx = (
            self.fx_series().reindex(s.index.union(self.fx_series().index)).ffill().reindex(s.index)
        )
        if fx.isna().all():
            raise PriceError(f"Kein EURUSD-Kurs für {symbol}")
        # Vor Beginn der FX-Reihe (2003-12) gibt es keinen EUR-Kurs → diese Tage entfallen
        s, fx = s[fx.notna()], fx[fx.notna()]
        return s / fx

    def last_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.prices["date"].max())

    # -- Kurse ---------------------------------------------------------------------
    def eurusd(self, at: date | datetime | str | None = None, live: bool = False) -> float:
        """USD je 1 EUR: live (EURUSD=X, 1m) oder letzter aux-Schluss ≤ at (None: letzter)."""
        if live:
            return self._live_raw(FX_SYMBOL)[0]
        s = self.fx_series()
        if at is not None:
            s = s[s.index <= pd.Timestamp(at).normalize()]
        if s.empty:
            raise PriceError(f"Kein EURUSD-Schluss ≤ {at}")
        return float(s.iloc[-1])

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), UTC)

    def _build(
        self, symbol: str, price: float, qt: datetime, source: str, fx: float | None
    ) -> Quote:
        cur = self.currency(symbol)
        if cur == "EUR":
            return Quote(symbol, price, cur, price, None, self._now(), source, qt)
        if cur != "USD":
            raise PriceError(f"Währung {cur} von {symbol} nicht unterstützt")
        assert fx is not None
        return Quote(symbol, price, cur, price / fx, fx, self._now(), source, qt)

    def close_on(self, symbol: str, on: date | datetime | str) -> Quote:
        """Letzter Schluss ≤ on (inkl. Hold-out-Zeitraum)."""
        s = self.series(symbol, "close")
        s = s[s.index <= pd.Timestamp(on).normalize()]
        if s.empty:
            raise PriceError(f"Kein Schlusskurs für {symbol} ≤ {on}")
        d = s.index[-1]
        fx = self.eurusd(d) if self.currency(symbol) != "EUR" else None
        return self._build(symbol, float(s.iloc[-1]), _utc(d), "close", fx)

    def last_close(self, symbol: str) -> Quote:
        s = self.series(symbol, "close")
        d = s.index[-1]
        fx = self.eurusd(d) if self.currency(symbol) != "EUR" else None
        return self._build(symbol, float(s.iloc[-1]), _utc(d), "close", fx)

    def _live_raw(self, symbol: str) -> tuple[float, datetime]:
        now = self._clock()
        hit = self._cache.get(symbol)
        if hit is not None and now - hit[0] < self.cache_seconds:
            return hit[1]
        fetch = self._fetcher or yfinance_fetcher
        try:
            price, qt = fetch(symbol)
        except PriceError:
            raise
        except Exception as exc:
            raise PriceError(f"Live-Kurs für {symbol} fehlgeschlagen: {exc}") from exc
        if not (price == price and price > 0):
            raise PriceError(f"Live-Kurs für {symbol}: ungültiger Preis {price}")
        self._cache[symbol] = (now, (float(price), _utc(qt)))
        return self._cache[symbol][1]

    def live_quote(self, symbol: str) -> Quote:
        cur = self.currency(symbol)
        price, qt = self._live_raw(symbol)
        fx = self._live_raw(FX_SYMBOL)[0] if cur != "EUR" else None
        return self._build(symbol, price, qt, "live", fx)
