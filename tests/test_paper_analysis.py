from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant.paper.account import TRADE_COLUMNS
from quant.paper.analysis import analyze, wilson_interval


def trades(n, win_frac=0.5, ret=1.0, symbol="A", reason="r", day=False):
    rows = []
    for i in range(n):
        w = i < n * win_frac
        t0 = pd.Timestamp("2024-02-01", tz="UTC") + pd.Timedelta(days=i)
        t1 = t0 + (pd.Timedelta(hours=3) if day else pd.Timedelta(days=5))
        pnl = 10.0 * (ret if w else -ret)
        rows.append(
            dict.fromkeys(TRADE_COLUMNS)
            | {
                "entry_ts": t0,
                "exit_ts": t1,
                "symbol": symbol,
                "qty": 1.0,
                "pnl_eur": pnl,
                "costs_eur": 1.0,
                "return_pct": pnl / 100 * 100,
                "holding_seconds": (t1 - t0).total_seconds(),
                "is_daytrade": day,
                "reason_entry": reason,
            }
        )
    return pd.DataFrame(rows)


def test_wilson_reference():
    # Handrechnung k=8, n=10: p=.8, z=1.96
    z = 1.959963984540054
    den = 1 + z * z / 10
    centre = (0.8 + z * z / 20) / den
    half = z * math.sqrt(0.8 * 0.2 / 10 + z * z / 400) / den
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(centre - half) and hi == pytest.approx(centre + half)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 5)[0] == 0.0 and wilson_interval(5, 5)[1] == 1.0
    assert math.isnan(wilson_interval(0, 0)[0])


def test_small_sample_and_groups():
    res = analyze(trades(10))
    assert res["evidence"] == "zu wenig Daten"
    assert res["overall"]["n"] == 10 and res["overall"]["hit_rate"] == 0.5
    assert res["overall"]["cost_share"] == pytest.approx(0.1)  # 10 / (5*11 + 5*9)
    assert "Selektion" in res["note"]
    df = pd.concat(
        [trades(20, symbol="A", reason="x"), trades(20, symbol="B", reason="y", day=True)]
    )
    r = analyze(df)
    assert set(r["by_symbol"].index) == {"A", "B"}
    assert set(r["by_holding"].index) == {"Daytrade", "länger"}
    assert r["by_reason"].loc["x", "n"] == 20


def test_evidence_levels():
    assert analyze(trades(40, win_frac=1.0, ret=1.0))["evidence"] == "positiv belegt"
    assert analyze(trades(40, win_frac=0.0, ret=1.0))["evidence"] == "negativ belegt"
    assert analyze(trades(40, win_frac=0.5, ret=1.0))["evidence"] == "KI enthält 0"
    assert analyze(trades(0))["evidence"] == "zu wenig Daten"


def test_benchmark_excess():
    df = trades(40, win_frac=1.0, ret=1.0)  # Rendite je Trade +0.10
    idx = pd.bdate_range("2024-01-01", "2024-06-30")
    bench = pd.Series(0.0, index=idx)
    r = analyze(df, bench)
    assert r["overall"]["mean_excess"] == pytest.approx(0.10)
    assert r["evidence"] == "positiv belegt"
    # Benchmark schlägt die Trades
    bench2 = pd.Series(0.05, index=idx)
    r2 = analyze(df, bench2)
    assert r2["overall"]["mean_excess"] < r["overall"]["mean_excess"]
    assert np.isfinite(r2["overall"]["excess_ci_low"])
