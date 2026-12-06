"""Intraday- gegen Overnight-Renditen (siehe docs/preregistration-intraday.md)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    """Zerlegt die Close-to-Close-Rendite eines Symbols in Nacht und Tag.

    Eingabe: Spalten date, open, high, low, close, dividends, ret.
    intraday_t = close_t/open_t - 1
    overnight_t = (open_t/close_{t-1}) * (1 + D_t/close_{t-1}) - 1   (Dividende zählt zur Nacht)
    cc_t = ret_t (Total Return). Identität: (1+overnight)(1+intraday) = (close_t + D_t)/close_{t-1}.
    Ungültige Tage (open/high/low fehlt oder <= 0, open == close bei high == low, kein Vortag)
    erhalten NaN in overnight und intraday; ``valid`` markiert sie.
    """
    d = df.sort_values("date").reset_index(drop=True)
    o, h, lo, c = (d[k].astype(float) for k in ("open", "high", "low", "close"))
    div = (
        d["dividends"].astype(float).fillna(0.0)
        if "dividends" in d
        else pd.Series(0.0, index=d.index)
    )
    prev = c.shift(1)
    valid = (
        o.notna()
        & h.notna()
        & lo.notna()
        & c.notna()
        & (o > 0)
        & (h > 0)
        & (lo > 0)
        & (c > 0)
        & ~((o == c) & (h == lo))
        & prev.notna()
        & (prev > 0)
    )
    intraday = (c / o - 1).where(valid)
    overnight = ((o / prev) * (1 + div / prev) - 1).where(valid)
    return pd.DataFrame(
        {
            "date": d["date"],
            "overnight": overnight,
            "intraday": intraday,
            "cc": d["ret"].astype(float),
            "valid": valid.astype(bool),
        }
    )


def symbol_frames(prices: pd.DataFrame, symbols, start=None, end=None) -> dict[str, pd.DataFrame]:
    """Zerlegung je Symbol, indiziert nach Datum, auf [start, end] begrenzt.

    Die Zerlegung läuft auf der vollen Historie (Vortag!) und wird danach geschnitten.
    """
    out = {}
    for sym in symbols:
        sub = prices[prices["symbol"] == sym]
        dec = decompose(sub).set_index("date")
        if start is not None:
            dec = dec[dec.index >= pd.Timestamp(start)]
        if end is not None:
            dec = dec[dec.index <= pd.Timestamp(end)]
        out[sym] = dec
    return out


def portfolio(prices: pd.DataFrame, symbols, start=None, end=None) -> pd.DataFrame:
    """Gleichgewichtetes Portfolio über die an t gültigen Symbole.

    cc wird auf denselben gültigen Symbolen gemittelt (Vergleichbarkeit mit Nacht/Tag).
    Tage ohne gültiges Symbol entfallen. Spalten: date (Index), overnight, intraday, cc, n.
    """
    frames = symbol_frames(prices, symbols, start, end)
    ov = pd.concat({s: f["overnight"] for s, f in frames.items()}, axis=1)
    idy = pd.concat({s: f["intraday"] for s, f in frames.items()}, axis=1)
    cc = pd.concat({s: f["cc"].where(f["valid"]) for s, f in frames.items()}, axis=1)
    n = ov.notna().sum(axis=1)
    out = pd.DataFrame(
        {"overnight": ov.mean(axis=1), "intraday": idy.mean(axis=1), "cc": cc.mean(axis=1), "n": n}
    )
    out = out[out["n"] > 0].sort_index()
    out.index.name = "date"
    return out


def nw_mean_test(x, alternative: str = "greater") -> dict:
    """Test E[x] = 0 mit Newey-West-Standardfehler (Bartlett-Gewichte).

    lag = floor(4 (T/100)^(2/9)). Varianz des Mittels: (gamma_0 + 2 sum_l w_l gamma_l) / T^2
    mit gamma_l = sum_t e_t e_{t-l} (ohne Kleinstichprobenkorrektur) – identisch zu statsmodels
    OLS(const) mit cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}.
    p-Wert aus der Normalverteilung (wie statsmodels bei HAC).
    """
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    t = len(a)
    lag = math.floor(4 * (t / 100) ** (2 / 9)) if t > 0 else 0
    if t < 3:
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "t": float("nan"),
            "p": float("nan"),
            "lag": lag,
            "n": t,
        }
    m = float(a.mean())
    e = a - m
    s = float(e @ e)
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k])
    se = math.sqrt(max(s, 0.0)) / t
    tv = m / se if se > 0 else float("nan")
    if alternative == "greater":
        p = float(stats.norm.sf(tv))
    elif alternative == "less":
        p = float(stats.norm.cdf(tv))
    else:
        p = float(2 * stats.norm.sf(abs(tv)))
    return {"mean": m, "se": se, "t": float(tv), "p": p, "lag": lag, "n": t}


def daytrade_net(
    port: pd.DataFrame, costs_profile: dict, portfolio_value_eur: float, fee_override=None
) -> pd.Series:
    """Netto-Tagesrendite von „zur Eröffnung kaufen, zum Schluss verkaufen" (gleichgewichtet).

    Je Symbol: Anteil 1/n_t des Kapitals, Roundtrip = 2 Seiten. Variable Kosten
    2 (half_spread + slippage)/1e4 auf den Anteil, im Portfolio ebenfalls 2 (hs+sl)/1e4.
    Fixgebühr: 2 x fee auf den Anteilswert pv/n je Symbol = 2 fee n/pv relativ zum Anteil;
    mit n Symbolen mit Gewicht 1/n ergibt sich im Portfolio 2 n fee / pv.
    net_t = intraday_t - [2 (hs + sl)/1e4 + 2 n_t fee / pv].
    """
    fee = float(costs_profile.get("fee_fixed_eur", 0.0) if fee_override is None else fee_override)
    var = (
        2
        * (
            float(costs_profile.get("half_spread_bps", 0.0))
            + float(costs_profile.get("slippage_bps", 0.0))
        )
        / 1e4
    )
    cost = var + 2 * port["n"].astype(float) * fee / float(portfolio_value_eur)
    return (port["intraday"] - cost).rename("daytrade_net")
