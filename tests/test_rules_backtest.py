import numpy as np
import pandas as pd
import pytest

from quant.rules import registry
from quant.rules.backtest import backtest_rule
from quant.rules.report import FAMILY, evaluate_rule
from quant.rules.spec import RuleSpec
from quant.validation.ledger import Ledger
from rules_helpers import COSTS, long_prices, uni

N = 330
IDX = pd.bdate_range("2020-01-01", periods=N)
VAR_BPS, FIX = 5e-4, 10e-4  # p: 2+3 bps, 1 EUR / 1000 EUR


def _prices():
    a = pd.Series(100 * 1.001 ** np.arange(N), index=IDX)
    b = pd.Series(100.0, index=IDX)
    b.iloc[270:] = 150.0
    return long_prices({"A": a, "B": b})


UNI = uni({"A": "p", "B": "p"})


def _spec(**kw):
    base = {
        "name": "mom",
        "criterion": "ret_1y",
        "top_n": 1,
        "rebalance_days": 10,
        "groups": ("g",),
    }
    return RuleSpec(**{**base, **kw})


def test_hand_calculation():
    """Bestandssimulation (drift_v1): Handel zum Schluss am Rebalance-Tag d, Kosten am Tag d,
    Rendite ab d+1; Fixgebühr relativ zum aktuellen Depotwert."""
    pr = _prices()
    bt = backtest_rule(_spec(), pr, UNI, COSTS, 1000)
    assert bt.start == IDX[252]
    dates = [r["date"] for r in bt.rebalances]
    assert dates == [IDX[252], IDX[262], IDX[272], IDX[282], IDX[292], IDX[302], IDX[312], IDX[322]]
    # ret_1y: A konstant ~0.286; B = 0 bis Index 269, danach 0.5 -> Wechsel am Rebalance IDX[272]
    assert [r["symbols"] for r in bt.rebalances[:3]] == [["A"], ["A"], ["B"]]
    ra = pr[pr.symbol == "A"].set_index("date")["adj_close"].pct_change()
    rb = pr[pr.symbol == "B"].set_index("date")["adj_close"].pct_change()
    c1 = VAR_BPS + FIX  # Kauf A am Schluss IDX[252], Depot 1000 €
    assert bt.net[IDX[252]] == pytest.approx(-c1)
    assert bt.net[IDX[253]] == pytest.approx(ra[IDX[253]])  # voll investiert ab d+1
    assert bt.cost[IDX[262]] == 0.0  # Rebalance ohne Wechsel: kein Handel
    # Wechsel am Schluss IDX[272]: Verkauf A + Kauf B, Fixgebühr auf gewachsenen Depotwert
    v272 = 1000 * (1 - c1) * float((1 + ra.loc[IDX[253] : IDX[272]]).prod())
    c2 = 2 * VAR_BPS + 2 * 1.0 / v272
    assert bt.cost[IDX[272]] == pytest.approx(c2)
    assert bt.net[IDX[272]] == pytest.approx((1 + ra[IDX[272]]) * (1 - c2) - 1)
    assert bt.net[IDX[273]] == pytest.approx(rb[IDX[273]])
    assert bt.cost.sum() == pytest.approx(c1 + c2)
    assert bt.n_trades == 3
    # Benchmark: echtes Buy-and-Hold, einmal kaufen (2 Fixgebühren), danach Drift
    ce = VAR_BPS + 2 * FIX
    assert bt.bench_ew.cost.sum() == pytest.approx(ce)
    assert bt.bench_ew.net[IDX[253]] == pytest.approx(0.5 * ra[IDX[253]] + 0.5 * rb[IDX[253]])
    wa = 0.5 * (1 + ra[IDX[253]]) / (1 + 0.5 * ra[IDX[253]] + 0.5 * rb[IDX[253]])
    assert bt.bench_ew.net[IDX[254]] == pytest.approx(wa * ra[IDX[254]] + (1 - wa) * rb[IDX[254]])
    assert bt.bench_spy is None
    assert bt.cost_share == pytest.approx(bt.cost.sum() / bt.gross.sum())


def test_min_trade_skips_small_drift():
    from quant.rules.backtest import simulate_holdings

    idx = pd.bdate_range("2021-01-01", periods=4)
    rets = pd.DataFrame({"A": [0, 0.01, 0.0, 0.0], "B": [0, -0.01, 0.0, 0.0]}, index=idx)
    tg = {idx[0]: {"A": 0.5, "B": 0.5}, idx[2]: {"A": 0.5, "B": 0.5}}
    _, _, _, turn, n = simulate_holdings(tg, rets, {"A": 0, "B": 0}, {"A": 1, "B": 1}, 1000, 25)
    assert n == 2 and turn[idx[2]] == 0.0  # Drift ≈ 5 € < 25 € → kein Handel
    _, _, _, turn, n = simulate_holdings(tg, rets, {"A": 0, "B": 0}, {"A": 1, "B": 1}, 1000, 1)
    assert n == 4 and turn[idx[2]] > 0


def test_trend_filter_cash():
    pr = _prices()
    spec = _spec(criterion="cost_low", rebalance_days=50, trend_filter=True)
    bt = backtest_rule(spec, pr, UNI, COSTS, 1000)
    # A und B kosten gleich -> Tie: stabil A. Trend A erst ab Index 199 gültig.
    assert bt.start == IDX[0]
    assert (bt.weights.loc[: IDX[199]] == 0).all().all()
    assert bt.net.loc[: IDX[199]].eq(0).all()
    assert bt.weights.loc[IDX[200], "A"] == 1.0
    assert bt.net[IDX[200]] < 0  # Kaufkosten am Schluss IDX[200]
    assert bt.net[IDX[201]] != 0


def test_inverse_vol_weights_sum():
    from quant.rules.backtest import select_weights

    spec = _spec(top_n=3, weighting="inverse_vol")
    sc = pd.Series({"A": 1.0, "B": 2.0, "C": 0.5})
    sg = pd.Series({"A": 0.1, "B": 0.2, "C": 0.4})
    w = select_weights(spec, sc, None, sg)
    assert sum(w.values()) == pytest.approx(1.0) and w["A"] == pytest.approx(w["B"] * 2)
    w2 = select_weights(
        _spec(top_n=3, weighting="inverse_vol", trend_filter=True),
        sc,
        pd.Series({"A": True, "B": False, "C": False}),
        sg,
    )
    assert w2 == {"A": pytest.approx(1 / 3)}


def test_evaluate_rule_ledger_and_report(tmp_path):
    pr = _prices()
    reg, led, out = tmp_path / "r.jsonl", tmp_path / "l.jsonl", tmp_path / "rep"
    registry.register(_spec(), reg, "s1")
    registry.register(_spec(name="mom2", top_n=2), reg, "s1")
    kw = {
        "prices": pr,
        "universe": UNI,
        "costs_cfg": COSTS,
        "ledger_path": led,
        "registry_path": reg,
        "out_dir": out,
        "snapshot": "s1",
    }
    r1 = evaluate_rule("mom", **kw)
    assert r1["n_trials"] == 2  # N = alle registrierten Versionen, auch noch nicht ausgewertete
    r1b = evaluate_rule("mom", **kw)  # kein neuer Versuch
    assert r1b["n_trials"] == 2 and len(Ledger(led).records()) == 1
    r2 = evaluate_rule("mom2", **kw)
    assert r2["n_trials"] == 2
    rec = Ledger(led).records()[0]
    assert rec["family"] == FAMILY and rec["name"] == "mom@v1"
    assert rec["params"]["backtest"] == "drift_v1" and rec["metrics"]["n_obs"] > 50
    text = (out / "mom-v1.md").read_text()
    assert "Bestandssimulation" in text and "VOR der Registrierung" in text
    assert "Kein belegter Vorteil" in text or "Historisch auffällig" in text
    assert registry.get("mom", path=reg)["spec_hash"] in text
