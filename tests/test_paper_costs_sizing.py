from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from paper_helpers import COSTS, UNIVERSE, make_service, t
from quant.paper.account import TRADE_COLUMNS, AccountError, PaperAccount
from quant.paper.analysis import (
    PHASE_EXPLORATORY,
    PHASE_FORWARD,
    PHASE_NONE,
    analyze,
    wilson_interval,
)
from quant.paper.costs_view import min_order_eur, trade_preview
from quant.paper.sizing import SizingError, suggest_amount, vol_for_symbol
from quant.validation.power import n_for_hit_rate, n_for_mean

PROFILES = {
    "standard": {"fee_fixed_eur": None},
    "zero_fee": {"fee_fixed_eur": 0.0},
}


def mk(tmp_path, profile="standard"):
    return PaperAccount.create(
        "a",
        1000.0,
        ts=t(1),
        journal_dir=tmp_path,
        universe=UNIVERSE,
        costs=COSTS,
        fractional=True,
        broker_profiles=PROFILES,
        broker_profile=profile,
    )


def test_broker_profile_new_and_old_journal(tmp_path):
    svc = make_service()
    q = svc.last_close("EUA")
    z = mk(tmp_path / "z", "zero_fee")
    assert z.buy("EUA", eur_amount=500.0, quote=q, ts=t(2))["cost_eur"] == pytest.approx(0.25)
    s = mk(tmp_path / "s")
    assert s.buy("EUA", eur_amount=500.0, quote=q, ts=t(2))["cost_eur"] == pytest.approx(1.25)
    # altes Journal ohne Feld -> standard
    path = tmp_path / "s" / "a.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    del lines[0]["broker_profile"]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    old = PaperAccount.load(
        "a",
        journal_dir=tmp_path / "s",
        universe=UNIVERSE,
        costs=COSTS,
        fractional=True,
        broker_profiles=PROFILES,
    )
    assert old.broker_profile == "standard"
    assert old.sell("EUA", quote=q, ts=t(3))["cost_eur"] > 1.0
    with pytest.raises(AccountError):
        mk(tmp_path / "x", "nope")


@pytest.mark.parametrize("profile", ["standard", "zero_fee"])
def test_preview_matches_booked(tmp_path, profile):
    q = make_service().last_close("USA")
    a = mk(tmp_path, profile)
    pv = trade_preview(a, "USA", q, eur_amount=400.0)
    b = a.buy("USA", eur_amount=400.0, quote=q, ts=t(2))
    assert pv["cost_buy_eur"] == pytest.approx(b["cost_eur"])
    assert pv["qty"] == pytest.approx(b["qty"])
    s = a.sell("USA", quote=q, ts=t(3))
    assert pv["est_cost_sell_eur"] == pytest.approx(s["cost_eur"])
    pq = trade_preview(mk(tmp_path / "q", profile), "USA", q, qty=2.0)
    assert pq["notional_eur"] == pytest.approx(2.0 * q.price_eur)


def test_breakeven_hand_and_warning():
    prof = {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 3.0}
    q = make_service().last_close("EUA")
    pv = trade_preview(prof, "EUA", q, eur_amount=500.0)
    notional = 500 - 1.25
    rt = 1.25 + (notional * 0.0005 + 1.0)
    assert pv["notional_eur"] == pytest.approx(notional)
    assert pv["roundtrip_cost_eur"] == pytest.approx(rt)
    assert pv["breakeven_pct"] == pytest.approx(rt / notional * 100)
    assert pv["warning"] and "Kosten fressen" in pv["warning"]
    big = trade_preview(prof, "EUA", q, eur_amount=100000.0)
    assert big["warning"] is None


def test_min_order_eur():
    prof = {"fee_fixed_eur": 1.0, "half_spread_bps": 2.0, "slippage_bps": 3.0}
    assert min_order_eur(prof) == pytest.approx(2 / (0.0025 - 0.001))
    assert min_order_eur({"fee_fixed_eur": 1.0, "half_spread_bps": 20.0}) is None


def test_sizing_caps():
    r = suggest_amount(1000, 1000, 0.25)  # Risiko: 1000*0.05/0.25 = 200
    assert r["amount_eur"] == pytest.approx(200) and r["binding"] == "Risiko-Ziel"
    assert r["risk_contribution_ann"] == pytest.approx(0.05)
    assert "Jahresvolatilität" in r["reason"] and "sagt nichts über Rendite" in r["reason"]
    assert suggest_amount(1000, 1000, 0.05)["amount_eur"] == pytest.approx(500)  # max_weight
    assert suggest_amount(1000, 80, 0.05)["amount_eur"] == pytest.approx(80)  # Cash
    with pytest.raises(SizingError):
        suggest_amount(1000, 1000, float("nan"))


def test_vol_for_symbol_nan_raises():
    with pytest.raises(SizingError):
        vol_for_symbol(make_service(), "USA")  # nur 10 Tage


def test_rule_in_trades(tmp_path):
    svc = make_service()
    q = svc.last_close("EUA")
    a = mk(tmp_path)
    a.buy("EUA", eur_amount=100.0, quote=q, rule="r@v1", ts=t(2))
    a.sell("EUA", quote=q, rule="r@v2", ts=t(3))
    tr = a.trades()
    assert list(tr.columns) == TRADE_COLUMNS
    assert tr.loc[0, "rule_entry"] == "r@v1" and tr.loc[0, "rule_exit"] == "r@v2"


def grp(n, symbol, win_frac=0.5, start="2024-02-01"):
    rows = []
    for i in range(n):
        w = i < n * win_frac
        t0 = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=i)
        pnl = 10.0 if w else -10.0
        rows.append(
            dict.fromkeys(TRADE_COLUMNS)
            | {
                "entry_ts": t0,
                "exit_ts": t0 + pd.Timedelta(days=3),
                "symbol": symbol,
                "pnl_eur": pnl + (i % 3),
                "costs_eur": 1.0,
                "return_pct": pnl / 10 + 0.1 * (i % 3),
                "holding_seconds": 3 * 86400.0,
                "is_daytrade": False,
                "reason_entry": "r",
                "rule_entry": "r@v1",
            }
        )
    return pd.DataFrame(rows)


def test_bonferroni_levels():
    one = analyze(grp(20, "A", 0.7))
    t1 = one["by_symbol"].iloc[0]
    assert one["k_compared"]["by_symbol"] == 1
    assert t1["hit_ci_low_adj"] == pytest.approx(t1["hit_ci_low"])
    assert t1["mean_ci_low_adj"] == pytest.approx(t1["mean_ci_low"])
    four = analyze(pd.concat([grp(20, s, 0.7) for s in "ABCD"]))
    assert four["k_compared"]["by_symbol"] == 4
    r = four["by_symbol"].loc["A"]
    assert r["hit_ci_low_adj"] < r["hit_ci_low"] and r["hit_ci_high_adj"] > r["hit_ci_high"]
    assert r["mean_ci_low_adj"] <= r["mean_ci_low"] and r["mean_ci_high_adj"] >= r["mean_ci_high"]
    assert r["alpha_adj"] == pytest.approx(0.05 / 4)
    from scipy.stats import norm

    lo, hi = wilson_interval(14, 20, float(norm.ppf(1 - 0.05 / 8)))
    assert r["hit_ci_low_adj"] == pytest.approx(lo) and r["hit_ci_high_adj"] == pytest.approx(hi)


def test_trades_needed_matches_power():
    r = analyze(grp(20, "A", 0.7))
    o = r["overall"]
    assert o["trades_needed_hit"] == n_for_hit_rate(o["hit_rate"])
    ret = grp(20, "A", 0.7)["return_pct"].to_numpy() / 100
    assert o["trades_needed_excess"] == n_for_mean(float(ret.mean()), float(ret.std(ddof=1)))
    assert o["missing_hit"] == max(0, o["trades_needed_hit"] - 20)
    half = analyze(grp(20, "A", 0.5))["overall"]
    assert half["trades_needed_hit"] is None and half["missing_hit"] is None


def test_phase_assignment():
    a = grp(4, "A", start="2024-02-01")  # Einstiege 1.-4. Feb
    b = a.copy()
    b["rule_entry"] = None
    c = a.copy()
    c["rule_entry"] = "x@v1"
    df = pd.concat([a, b, c], ignore_index=True)
    reg = {"r@v1": pd.Timestamp("2024-02-03", tz="UTC")}
    res = analyze(df, rule_registered_at=reg)
    ph = res["trades"]["phase"]
    assert list(ph[:4]) == [PHASE_EXPLORATORY] * 2 + [PHASE_FORWARD] * 2
    assert set(ph[4:8]) == {PHASE_NONE}
    assert set(ph[8:]) == {PHASE_EXPLORATORY}  # unregistrierte Regel
    assert "r@v1 | " + PHASE_FORWARD in res["by_rule_phase"].index
    assert "echter Test" in res["note"]
    assert not math.isnan(res["by_rule"].loc["r@v1", "hit_rate"])
    assert np.isfinite(res["by_rule"].loc["r@v1", "mean_return"])
