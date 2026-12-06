"""Qualitätsprüfungen je Symbol. Fundstellen werden nur markiert, nie entfernt."""

from __future__ import annotations

import pandas as pd

CHECKS = [
    "duplicate_dates",
    "gap",
    "nan_price",
    "nonpositive_price",
    "ohlc_inconsistent",
    "zero_volume",
    "outlier",
    "possible_split",
    "stale",
    "adj_inconsistent",
]
GAP_DAYS = 5
RET_OUTLIER = 0.25
Z_OUTLIER = 10.0
JUMP = 0.40
STALE_RUN = 5
ADJ_TOL = 0.005


def _f(check: str, date, detail: str, severity: str = "warn") -> dict:
    d = None if date is None or pd.isna(date) else pd.Timestamp(date).strftime("%Y-%m-%d")
    return {"check": check, "date": d, "detail": detail, "severity": severity}


def check_symbol(df: pd.DataFrame) -> list[dict]:
    """Prüft die Zeilen eines Symbols (Spalten wie in prices.parquet)."""
    out: list[dict] = []
    if df.empty:
        return out
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for d in df.loc[df["date"].duplicated(keep=False), "date"].drop_duplicates():
        out.append(_f("duplicate_dates", d, "Datum mehrfach vorhanden", "error"))
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)

    gaps = df["date"].diff().dt.days
    for i in df.index[gaps > GAP_DAYS]:
        out.append(
            _f(
                "gap",
                df.at[i, "date"],
                f"{int(gaps[i])} Kalendertage seit {df.at[i - 1, 'date']:%Y-%m-%d}",
            )
        )

    for col in ("open", "high", "low", "close", "adj_close"):
        if col not in df.columns:
            continue
        for d in df.loc[df[col].isna(), "date"]:
            out.append(_f("nan_price", d, f"{col} ist NaN", "error"))

    price_cols = [c for c in ("open", "high", "low", "close", "adj_close") if c in df.columns]
    for c in price_cols:
        for i in df.index[df[c] <= 0]:
            out.append(_f("nonpositive_price", df.at[i, "date"], f"{c}={df.at[i, c]}", "error"))

    bad = (df["high"] < df["low"]) | (df["close"] > df["high"]) | (df["close"] < df["low"])
    if "open" in df.columns:
        bad = bad | (df["open"] > df["high"]) | (df["open"] < df["low"])
    for i in df.index[bad.fillna(False)]:
        r = df.loc[i]
        out.append(
            _f(
                "ohlc_inconsistent",
                r["date"],
                f"open={r.get('open')} low={r['low']} high={r['high']} close={r['close']}",
                "error",
            )
        )

    for d in df.loc[df["volume"] == 0, "date"]:
        out.append(_f("zero_volume", d, "Volumen 0"))

    ret = df["adj_close"].pct_change(fill_method=None)
    med = ret.median()
    mad = (ret - med).abs().median()
    z = 0.6745 * (ret - med) / mad if mad and mad > 0 else pd.Series(0.0, index=ret.index)
    flag = (ret.abs() > RET_OUTLIER) | (z.abs() > Z_OUTLIER)
    for i in df.index[flag.fillna(False)]:
        out.append(
            _f("outlier", df.at[i, "date"], f"ret={ret[i]:.4f}, robuster z={z[i]:.1f}", "info")
        )

    chg = df["close"].pct_change(fill_method=None)
    splits = (
        df["stock_splits"].fillna(0)
        if "stock_splits" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    for i in df.index[(chg.abs() > JUMP) & (splits == 0)]:
        out.append(
            _f(
                "possible_split",
                df.at[i, "date"],
                f"close-Änderung {chg[i]:.2%} ohne Split-Eintrag",
            )
        )

    run_id = (df["close"] != df["close"].shift()).cumsum()
    for _, grp in df.groupby(run_id):
        if len(grp) >= STALE_RUN:
            out.append(
                _f(
                    "stale",
                    grp["date"].iloc[0],
                    f"{len(grp)} identische Schlusskurse in Folge ({grp['close'].iloc[0]})",
                )
            )

    if "dividends" in df.columns:
        rc = (df["close"] + df["dividends"].fillna(0)) / df["close"].shift(1) - 1
        diff = (ret - rc).abs()
        for i in df.index[diff > ADJ_TOL]:
            out.append(
                _f(
                    "adj_inconsistent",
                    df.at[i, "date"],
                    f"ret={ret[i]:.4f} vs. ret_check={rc[i]:.4f}",
                )
            )
    return out


def history_start(df: pd.DataFrame) -> str | None:
    if df.empty:
        return None
    return pd.to_datetime(df["date"]).min().strftime("%Y-%m-%d")


def summarize(findings_by_symbol: dict[str, list[dict]]) -> pd.DataFrame:
    """Anzahl je Symbol und Prüfung (Zeilen: Symbol, Spalten: CHECKS)."""
    rows = {
        sym: {c: sum(1 for f in fs if f["check"] == c) for c in CHECKS}
        for sym, fs in findings_by_symbol.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=CHECKS).fillna(0).astype(int)


AUX_CHECKS = ["duplicate_dates", "gap", "nan_price", "outlier"]


def check_aux(df: pd.DataFrame) -> list[dict]:
    """Prüft eine Hilfsreihe (Spalten date, close): nur Lücken, NaN, Ausreißer (kein Volumen)."""
    out: list[dict] = []
    if df.empty:
        return out
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for d in df.loc[df["date"].duplicated(keep=False), "date"].drop_duplicates():
        out.append(_f("duplicate_dates", d, "Datum mehrfach vorhanden", "error"))
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)
    gaps = df["date"].diff().dt.days
    for i in df.index[gaps > GAP_DAYS]:
        out.append(
            _f(
                "gap",
                df.at[i, "date"],
                f"{int(gaps[i])} Kalendertage seit {df.at[i - 1, 'date']:%Y-%m-%d}",
            )
        )
    for d in df.loc[df["close"].isna(), "date"]:
        out.append(_f("nan_price", d, "close ist NaN", "error"))
    diff = df["close"].diff()
    med = diff.median()
    mad = (diff - med).abs().median()
    if mad and mad > 0:
        z = 0.6745 * (diff - med) / mad
        for i in df.index[(z.abs() > Z_OUTLIER).fillna(False)]:
            out.append(
                _f(
                    "outlier",
                    df.at[i, "date"],
                    f"Änderung={diff[i]:.4f}, robuster z={z[i]:.1f}",
                    "info",
                )
            )
    return out


__all__ = ["AUX_CHECKS", "CHECKS", "check_aux", "check_symbol", "history_start", "summarize"]
