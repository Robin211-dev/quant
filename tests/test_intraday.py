"""Intraday-Studie: nur synthetische Daten."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from quant.reporting.intraday import StudyAlreadyRun, run_intraday_study
from quant.research.intraday import daytrade_net, decompose, nw_mean_test, portfolio
from quant.validation.ledger import Ledger

SYMS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ")
COSTS = {
    "profiles": {"us_etf": {"fee_fixed_eur": 1.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}}
}


def _sym(seed, n=400, start="2005-01-03", div_every=60):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n))
    prev = np.r_[close[0], close[:-1]]
    open_ = prev * (1 + rng.normal(0.0004, 0.004, n))
    high = np.maximum(open_, close) * 1.003
    low = np.minimum(open_, close) * 0.997
    div = np.zeros(n)
    div[::div_every] = 0.5
    ret = (close + div) / prev - 1
    ret[0] = np.nan
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "dividends": div,
            "ret": ret,
        }
    )


def _prices(n=400, syms=SYMS):
    parts = []
    for i, s in enumerate(syms):
        d = _sym(i, n)
        d["symbol"] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_decompose_identity_with_dividend():
    d = decompose(_sym(1))
    v = d[d["valid"]]
    assert len(v) > 300
    lhs = (1 + v["overnight"]) * (1 + v["intraday"])
    # Ex-Tage: Spezifikation liefert (c/p)(1+D/p) statt (c+D)/p, Differenz ~ D/p*(c/p-1) (< 5e-4);
    # ohne Dividende exakt.
    raw = _sym(1).set_index("date").loc[v["date"]]
    nodiv = (raw["dividends"] == 0).to_numpy()
    np.testing.assert_allclose(lhs[nodiv], 1 + v["cc"][nodiv], rtol=0, atol=1e-12)
    np.testing.assert_allclose(lhs, 1 + v["cc"], rtol=0, atol=5e-4)


def test_decompose_dividend_and_invalid():
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=5),
            "open": [100, 101.0, np.nan, 50.0, 103.0],
            "high": [101, 102.0, 103.0, 50.0, 104.0],
            "low": [99, 100.0, 99.0, 50.0, 102.0],
            "close": [100, 102.0, 101.0, 50.0, 103.5],
            "dividends": [0, 1.0, 0, 0, 0],
            "ret": [np.nan, 0.03, -0.0098, -0.5, 1.07],
        }
    )
    d = decompose(df)
    assert d["valid"].tolist() == [False, True, False, False, True]
    assert d.loc[1, "overnight"] == pytest.approx(101 / 100 * (1 + 1 / 100) - 1)
    assert d.loc[1, "intraday"] == pytest.approx(102 / 101 - 1)
    assert d[["overnight", "intraday"]].iloc[[0, 2, 3]].isna().all().all()  # open==close,h==l, NaN
    assert d.loc[4, "overnight"] == pytest.approx(103 / 50 - 1)


def test_portfolio_n_counts_valid_symbols():
    p = _prices(120)
    idx = p.index[(p["symbol"] == "QQQ")][10]
    p.loc[idx, "open"] = np.nan
    port = portfolio(p, SYMS)
    day = p.loc[idx, "date"]
    assert port.loc[day, "n"] == 5
    assert port["n"].max() == 6
    assert port.loc[day, "intraday"] == pytest.approx(
        np.mean(
            [(g["close"] / g["open"] - 1).iloc[10] for s, g in p.groupby("symbol") if s != "QQQ"]
        )
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_nw_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=1500)
    x = 0.05 + e + 0.4 * np.r_[0, e[:-1]]
    r = nw_mean_test(x)
    assert r["lag"] == int(np.floor(4 * (1500 / 100) ** (2 / 9)))
    fit = sm.OLS(x, np.ones(len(x))).fit(
        cov_type="HAC", cov_kwds={"maxlags": r["lag"], "use_correction": False}
    )
    assert r["se"] == pytest.approx(float(fit.bse[0]), rel=1e-10)
    assert r["t"] == pytest.approx(float(fit.tvalues[0]), rel=1e-10)
    assert r["p"] == pytest.approx(float(stats.norm.sf(fit.tvalues[0])), rel=1e-8)


def test_daytrade_net_hand():
    port = pd.DataFrame({"intraday": [0.01, 0.0], "n": [6, 3]})
    net = daytrade_net(port, COSTS["profiles"]["us_etf"], 1000)
    assert net.iloc[0] == pytest.approx(0.01 - (0.0006 + 0.012))
    assert net.iloc[1] == pytest.approx(0.0 - (0.0006 + 0.006))
    nofee = daytrade_net(port, COSTS["profiles"]["us_etf"], 1000, fee_override=0)
    assert nofee.iloc[0] == pytest.approx(0.01 - 0.0006)


def _run(tmp_path, prices=None, **kw):
    return run_intraday_study(
        _prices() if prices is None else prices,
        COSTS,
        Ledger(tmp_path / "ledger.jsonl"),
        "snap",
        tmp_path / "out" / "intraday.md",
        lock_file=tmp_path / "x.lock",
        interpretation_path=tmp_path / "none.md",
        primary=("2005-01-03", "2006-03-31"),
        replication=("2006-04-03", "2006-07-31"),
        **kw,
    )


def test_study_runs_once_and_logs_two(tmp_path):
    res = _run(tmp_path)
    md = (tmp_path / "out" / "intraday.md").read_text()
    assert "ID-H1" in md and "ID-H2" in md and "Holm" in md
    assert (tmp_path / "out" / "intraday.png").exists()
    recs = Ledger(tmp_path / "ledger.jsonl").records()
    assert len(recs) == 2 and {r["family"] for r in recs} == {"intraday_v1"}
    assert (tmp_path / "x.lock").exists()
    assert len(res["reject"]) == 2
    with pytest.raises(StudyAlreadyRun):
        _run(tmp_path)


def test_lock_file_blocks(tmp_path):
    (tmp_path / "x.lock").write_text("x")
    with pytest.raises(StudyAlreadyRun):
        _run(tmp_path)
    assert not (tmp_path / "ledger.jsonl").exists()


def test_ledger_family_blocks(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    led.log("intraday_v1", "a", {}, {"sr_period": 0.1, "n_obs": 5}, "s")
    with pytest.raises(StudyAlreadyRun):
        _run(tmp_path)
    assert not (tmp_path / "x.lock").exists()


def test_missing_symbols(tmp_path):
    with pytest.raises(ValueError, match="fehlen"):
        _run(tmp_path, prices=_prices(syms=SYMS[:5]))
