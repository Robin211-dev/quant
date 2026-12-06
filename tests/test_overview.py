import numpy as np
import pandas as pd
import pytest

from quant.overview.metrics import gjr_vol_forecast, symbol_metrics
from quant.overview.ranking import CRITERIA, build_overview, cost_roundtrip_bps, rank
from quant.validation.metrics import max_drawdown, sharpe


def frame(n=900, seed=1, sym="X", drift=0.0003):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.01, n)
    p = 100 * np.cumprod(1 + r)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2015-01-01", periods=n),
            "symbol": sym,
            "close": p,
            "adj_close": p,
            "open": p,
            "high": p * 1.001,
            "low": p * 0.999,
            "volume": 1000.0,
        }
    )


def test_returns_by_hand():
    df = frame(1000)
    m = symbol_metrics(df)
    a = df["adj_close"].to_numpy()
    assert m["ret_1m"] == pytest.approx(a[-1] / a[-22] - 1)
    assert m["ret_1y"] == pytest.approx(a[-1] / a[-253] - 1)
    assert m["ret_3y"] == pytest.approx(a[-1] / a[-757] - 1)
    assert m["mom_12_1"] == pytest.approx(a[-22] / a[-253] - 1)
    assert m["above_sma200"] == bool(a[-1] > a[-200:].mean())
    r = a[1:] / a[:-1] - 1
    assert m["vol_1y"] == pytest.approx(r[-252:].std(ddof=1) * np.sqrt(252))
    assert m["sharpe_3y"] == pytest.approx(r[-756:].mean() / r[-756:].std(ddof=1) * np.sqrt(252))
    assert m["sharpe_3y"] == pytest.approx(sharpe(r[-756:], 252))
    w = np.cumprod(1 + r[-756:])
    assert m["mdd_3y"] == pytest.approx((w / np.maximum.accumulate(w) - 1).min())
    assert m["mdd_3y"] == pytest.approx(max_drawdown(r[-756:]))


def test_missing_history_is_nan():
    m = symbol_metrics(frame(100))
    assert np.isnan(m["ret_1y"]) and np.isnan(m["sharpe_3y"]) and np.isnan(m["mom_12_1"])
    assert np.isnan(m["vol_forecast_ann"]) and m["above_sma200"] is None
    assert not np.isnan(m["ret_1m"])


def test_causality_as_of():
    df = frame(1000)
    cut = df["date"].iloc[800]
    a = symbol_metrics(df, as_of=cut)
    b = symbol_metrics(df[df["date"] <= cut])
    for k, v in a.items():
        if isinstance(v, float) and np.isnan(v):
            assert np.isnan(b[k])
        else:
            assert v == b[k], k


def test_gjr_forecast():
    df = frame(1500, seed=3)
    r = pd.Series(df["adj_close"].pct_change().dropna().to_numpy())
    v, failed = gjr_vol_forecast(r)
    assert np.isfinite(v) and v > 0 and not failed
    assert 0.05 < v < 0.5  # ~16 % p.a. bei 1 % Tagesvol
    v2, f2 = gjr_vol_forecast(r.iloc[:100])
    assert np.isnan(v2) and not f2


def test_cost_roundtrip():
    prof = {"fee_fixed_eur": 1.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}
    # Fixgebühr 1 EUR bei 10000 EUR = 1 bps je Seite
    assert cost_roundtrip_bps(prof, 10000) == pytest.approx(2 * (1 + 2) + 2 * 1.0)


def make_overview():
    return pd.DataFrame(
        {
            "symbol": list("ABCD"),
            "group": ["g1", "g1", "g2", "g2"],
            "survivorship": ["low", "low", "low", "high"],
            "vol_forecast_ann": [0.2, np.nan, 0.1, 0.3],
            "sharpe_3y": [0.5, 1.0, np.nan, 0.2],
            "mom_12_1": [0.1, 0.2, 0.3, 0.4],
            "ret_1y": [0.1, 0.2, 0.3, 0.4],
            "cost_roundtrip_bps": [10.0, 5.0, 20.0, 7.0],
        }
    )


def test_rank_order_nan_and_filters():
    ov = make_overview()
    r = rank(ov, "vol_forecast_low", 4)
    assert list(r["symbol"]) == ["C", "A", "D"]  # B ohne Prognose → kein Rang
    assert list(r["rank"]) == [1, 2, 3]
    assert list(rank(ov, "sharpe_3y", 4)["symbol"]) == ["B", "A", "D"]
    assert list(rank(ov, "cost_low", 2)["symbol"]) == ["B", "D"]
    assert list(rank(ov, "mom_12_1", 2, groups=["g2"])["symbol"]) == ["D", "C"]
    assert list(rank(ov, "mom_12_1", 3, exclude_high_survivorship=True)["symbol"]) == [
        "C",
        "B",
        "A",
    ]


@pytest.mark.parametrize("bad", [0, -1, 5, 1.5])
def test_rank_top_n_validation(bad):
    with pytest.raises(ValueError):
        rank(make_overview(), "ret_1y", bad)
    with pytest.raises(ValueError):
        rank(make_overview(), "nope", 1)


def test_every_criterion_has_evidence():
    assert {"vol_forecast_low", "sharpe_3y", "mom_12_1", "ret_1y", "cost_low"} <= set(CRITERIA)
    for spec in CRITERIA.values():
        assert spec["evidence"].strip() and spec["label"] and spec["evidence_ref"]
        assert isinstance(spec["ascending"], bool) and spec["column"]


def test_build_overview_and_report(tmp_path):
    from quant.overview.report import write_overview

    prices = pd.concat([frame(900, 1, "A"), frame(300, 2, "B")], ignore_index=True)
    uni = [
        {
            "symbol": s,
            "name": s,
            "group": "g",
            "survivorship": sv,
            "cost_profile": "p",
            "currency": "USD",
            "calendar": "XNYS",
        }
        for s, sv in (("A", "high"), ("B", "low"), ("Z", "low"))
    ]
    costs = {
        "portfolio_value_eur": 10000,
        "profiles": {"p": {"fee_fixed_eur": 1.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}},
    }
    ov = build_overview(prices, uni, costs, quality_counts={"A": 0, "B": 2})
    assert list(ov["symbol"]) == ["A", "B"]
    assert ov.loc[0, "cost_roundtrip_bps"] == pytest.approx(8.0)
    assert "Survivorship-Bias" in ov.loc[0, "warnings"]
    assert "Datenqualität" in ov.loc[1, "warnings"] and "kurze Historie" in ov.loc[1, "warnings"]
    out = tmp_path / "o.md"
    top = write_overview(out, ov, "ret_1y", 1)
    assert len(top) == 1 and "Keine Anlageberatung" in out.read_text(encoding="utf-8")
