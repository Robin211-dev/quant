"""Backtest-Engine: Zeitkonvention (kein Look-ahead in der Ausführung) und Kosten."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_price_frame
from quant.backtest.engine import CostModel, cost_sensitivity, run_backtest

ZERO = CostModel(0.0)


def _rets(n=5):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series([0.0, 0.01, -0.02, 0.03, 0.01][:n], index=idx)


def test_position_applies_to_next_period():
    r = _rets()
    target = pd.Series([1.0, 0, 0, 0, 0], index=r.index)  # Signal am Schluss Tag 0
    res = run_backtest(target, r, ZERO)
    # Position gilt für die Rendite von Tag 1, nicht Tag 0
    assert res.gross.tolist() == pytest.approx([0, 0.01, 0, 0, 0])


def test_lag_delays_execution():
    r = _rets()
    target = pd.Series([1.0, 0, 0, 0, 0], index=r.index)
    res = run_backtest(target, r, ZERO, lag=1)
    assert res.gross.tolist() == pytest.approx([0, 0, -0.02, 0, 0])


def test_same_day_signal_cannot_profit_on_random_walk():
    """Ein Signal aus der Rendite von Tag t (bekannt zum Schluss t) darf auf einem
    Random Walk keinen systematischen Gewinn bringen; ein Look-ahead-Signal schon."""
    df = make_price_frame(n=5000, seed=9)
    r = df["ret"]
    causal = np.sign(r)  # nutzt Info bis t
    leaky = np.sign(r.shift(-1)).fillna(0)  # nutzt Rendite t+1 (verboten)
    g_causal = run_backtest(causal, r, ZERO).gross
    g_leaky = run_backtest(leaky, r, ZERO).gross
    se = r.std() / np.sqrt(len(r))
    assert abs(g_causal.mean()) < 3 * se
    assert g_leaky.mean() > 20 * se  # die Engine selbst „rettet" kein Leak – Test muss es zeigen


def test_costs_charged_on_turnover():
    r = _rets()
    costs = CostModel(variable_bps=10.0, fixed_bps=1.0)
    hold = run_backtest(pd.Series(1.0, index=r.index), r, costs)
    # nur ein Einstieg: 10 bps + 1 bp
    assert hold.total_cost == pytest.approx(11e-4)
    flip = run_backtest(pd.Series([1.0, 0, 1, 0, 1], index=r.index), r, costs)
    # Haltepositionen [0,1,0,1,0] → vier Trades
    assert flip.turnover.sum() == pytest.approx(4)
    assert flip.total_cost == pytest.approx(4 * 11e-4)
    assert (flip.net <= flip.gross + 1e-15).all()


def test_cost_model_is_mandatory():
    r = _rets()
    with pytest.raises(TypeError):
        run_backtest(pd.Series(1.0, index=r.index), r, None)


def test_cost_from_config():
    c = CostModel.from_config("us_etf")
    assert c.variable_bps == pytest.approx(3.0)  # 1 bp halber Spread + 2 bps Slippage
    assert c.fixed_bps == pytest.approx(1.0)  # 1 € / 10 000 €


def test_cost_sensitivity_monotonic():
    df = make_price_frame(n=500, seed=2)
    target = (df["ret"].rolling(5).mean() > 0).astype(float)
    res = cost_sensitivity(target, df["ret"], CostModel(5.0, 1.0))
    sums = [res[m].sum() for m in sorted(res)]
    assert sums == sorted(sums, reverse=True)


def test_index_mismatch_rejected():
    r = _rets()
    with pytest.raises(ValueError):
        run_backtest(pd.Series(1.0, index=r.index[::-1]), r.iloc[::-1], ZERO)
