"""Qualitätsprüfungen: je ein gezielt injizierter Fehler."""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.quality import check_symbol, history_start, summarize
from quant.reporting.quality_report import write_quality_report
from test_data_store_clean import make_df


def clean(n=60):
    df = make_df(n)
    df["symbol"] = "AAA"
    return df


def checks(df):
    return {f["check"] for f in check_symbol(df)}


def test_clean_reports_nothing():
    assert check_symbol(clean()) == []
    assert history_start(clean()) == "2024-11-01"


def test_duplicates():
    df = clean()
    assert "duplicate_dates" in checks(pd.concat([df, df.iloc[[3]]]))


def test_gap():
    df = clean().drop(index=range(10, 20))
    assert "gap" in checks(df)


def test_nan_price():
    df = clean()
    df.loc[5, "close"] = float("nan")
    assert "nan_price" in checks(df)


def test_nonpositive():
    df = clean()
    df.loc[5, "open"] = 0.0
    assert "nonpositive_price" in checks(df)


def test_ohlc():
    df = clean()
    df.loc[7, "high"] = df.loc[7, "low"] - 1
    assert "ohlc_inconsistent" in checks(df)
    df = clean()
    df.loc[7, "close"] = df.loc[7, "high"] + 1
    assert "ohlc_inconsistent" in checks(df)


def test_zero_volume():
    df = clean()
    df.loc[9, "volume"] = 0
    assert "zero_volume" in checks(df)


def test_outlier():
    df = clean()
    df.loc[30:, ["adj_close", "close"]] *= 1.3
    df.loc[30:, ["open", "high", "low"]] *= 1.3
    assert "outlier" in checks(df)


def test_possible_split_and_known_split():
    df = clean()
    df.loc[30:, ["close", "adj_close", "open", "high", "low"]] *= 0.5
    assert "possible_split" in checks(df)
    df.loc[30, "stock_splits"] = 2.0
    assert "possible_split" not in checks(df)


def test_stale():
    df = clean()
    for c in ("open", "high", "low", "close", "adj_close"):
        df.loc[10:15, c] = df.loc[10, c]
    assert "stale" in checks(df)


def test_adj_inconsistent():
    df = clean()
    df.loc[20:, "adj_close"] *= 0.95
    assert "adj_inconsistent" in checks(df)


def test_summary_and_report(tmp_path):
    df = clean()
    df.loc[5, "volume"] = 0
    findings = {"AAA": check_symbol(df)}
    s = summarize(findings)
    assert s.loc["AAA", "zero_volume"] == 1
    out = write_quality_report(
        df,
        [{"symbol": "AAA", "group": "g", "survivorship": "low"}],
        findings,
        "abc123",
        tmp_path / "r" / "data_quality.md",
    )
    text = out.read_text(encoding="utf-8")
    assert "abc123" in text and "zero_volume" in text and "AAA" in text


def test_report_max_details(tmp_path):
    df = clean()
    df["volume"] = 0
    out = write_quality_report(df, [], {"AAA": check_symbol(df)}, "id", tmp_path / "q.md")
    assert out.read_text(encoding="utf-8").count("[warn]: Volumen 0") == 10


@pytest.mark.parametrize("n", [1, 2])
def test_tiny_frames_do_not_crash(n):
    check_symbol(clean().head(n))


def test_nan_open_high_low():
    for col in ("open", "high", "low"):
        df = clean()
        df.loc[5, col] = float("nan")
        assert "nan_price" in checks(df), col


def test_open_outside_range():
    df = clean()
    df.loc[7, "open"] = df.loc[7, "high"] * 1.05
    assert "ohlc_inconsistent" in checks(df)
