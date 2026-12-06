import numpy as np
import pandas as pd
import pytest

from quant.rules.signals import score_panel, trend_ok, var_panel
from rules_helpers import long_prices, walk

CRITERIA_FAST = ["sharpe_3y", "mom_12_1", "ret_1y", "vol_1y_low", "cost_low"]
COSTS = {"A": 10.0, "B": 20.0}


def _prices(n=1000):
    return long_prices({"A": walk(n, 1), "B": walk(n - 37, 2, start="2010-03-01")})


def _causal(fn, prices, cuts):
    """Wert am Tag t bleibt gleich, wenn Daten nach t abgeschnitten werden."""
    full = fn(prices)
    dates = np.sort(prices["date"].unique())
    for c in cuts:
        cutoff = pd.Timestamp(dates[c])
        part = fn(prices[prices["date"] <= cutoff]).loc[:cutoff]
        pd.testing.assert_frame_equal(
            part,
            full.loc[:cutoff].reindex(part.index),
            check_exact=False,
            rtol=1e-6,
            atol=1e-12,
            check_freq=False,
        )


@pytest.mark.parametrize("crit", CRITERIA_FAST)
def test_scores_causal(crit):
    _causal(lambda p: score_panel(p, ["A", "B"], crit, COSTS), _prices(), [300, 500, 800])


def test_gjr_score_causal():
    _causal(
        lambda p: score_panel(
            p, ["A", "B"], "vol_forecast_low", garch_min_train=400, garch_refit=21
        ),
        _prices(700),
        [450, 560],
    )


def test_trend_causal():
    _causal(lambda p: trend_ok(p, ["A", "B"]).astype(float), _prices(), [250, 600])


def test_checker_detects_leak():
    def leaky(p):
        return score_panel(p, ["A", "B"], "ret_1y").shift(-1)

    with pytest.raises(AssertionError):
        _causal(leaky, _prices(400), [300])


def test_score_values_and_signs():
    pr = _prices(400)
    s = score_panel(pr, ["A", "B"], "ret_1y")
    a = pr[pr.symbol == "A"].set_index("date")["adj_close"]
    assert s["A"].iloc[300] == pytest.approx(a.iloc[300] / a.iloc[300 - 252] - 1)
    assert s["A"].iloc[:252].isna().all()
    v = score_panel(pr, ["A", "B"], "vol_1y_low").dropna()
    assert (v < 0).all().all()
    c = score_panel(pr, ["A", "B"], "cost_low", COSTS)
    assert (c["A"].dropna() == -10.0).all() and c["B"].iloc[:30].isna().all()
    with pytest.raises(Exception, match="Unbekanntes"):
        score_panel(pr, ["A"], "nope")


def test_trend_ok_nan_false():
    t = trend_ok(_prices(300), ["A", "B"])
    assert t.dtypes.eq(bool).all()
    assert not t["A"].iloc[:199].any()


def test_gjr_cache(tmp_path):
    pr = _prices(700)
    kw = {"garch_min_train": 450, "garch_refit": 50, "cache_dir": tmp_path, "snapshot_id": "s1"}
    s1 = score_panel(pr, ["A"], "vol_forecast_low", **kw)
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    s2 = score_panel(pr, ["A"], "vol_forecast_low", **kw)
    pd.testing.assert_frame_equal(s1, s2)
    assert s1["A"].notna().sum() > 100
    v = var_panel(pr, ["A"], tmp_path, "s1", 450, 50)
    assert (v["A"].dropna() > 0).all()


def test_gjr_last_origin_present():
    s = score_panel(_prices(700), ["A"], "vol_forecast_low", garch_min_train=450, garch_refit=50)
    assert np.isfinite(s["A"].iloc[-1])
