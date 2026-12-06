"""Hold-out-Test: strikte Trennung und Sperre gegen Wiederholung (synthetische Daten)."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_price_frame
from quant.backtest.engine import CostModel
from quant.models.ml.panel import build_panel
from quant.reporting import holdout as ho
from quant.validation.ledger import Ledger

HS = "2014-06-02"


def _prices():
    parts = []
    for i, sym in enumerate(["SPY", "QQQ", "AAPL"]):
        df = make_price_frame(n=1300, seed=300 + i).reset_index(names="date")
        df["symbol"] = sym
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


UNIVERSE = [
    {"symbol": "SPY", "group": "us_etf", "cost_profile": "us_etf"},
    {"symbol": "QQQ", "group": "us_etf", "cost_profile": "us_etf"},
    {"symbol": "AAPL", "group": "us_largecap", "cost_profile": "us_largecap"},
]


def test_split_holdout_is_strict():
    data = build_panel(_prices(), 5)
    train, test = ho.split_holdout(data, pd.Timestamp(HS))
    hs = np.datetime64(pd.Timestamp(HS))
    assert (data.t1[train] < hs).all()  # kein Train-Label reicht in den Hold-out
    assert (data.t0[test] >= hs).all()
    assert len(np.intersect1d(train, test)) == 0


@pytest.mark.slow
def test_runs_once_only(tmp_path, monkeypatch):
    monkeypatch.setattr(CostModel, "from_config", classmethod(lambda cls, p: cls(3.0, 1.0)))
    monkeypatch.setattr(
        ho, "vol_forecasts", lambda r: ho_fake_vol(r)
    )  # GARCH-Fits hier unnötig; H1-Logik bleibt gleich
    monkeypatch.setattr(ho, "H1_SYMBOLS", ["SPY", "QQQ"])  # synthetisches Universum
    led = Ledger(tmp_path / "ledger.jsonl")
    out = tmp_path / "holdout.md"
    lock = tmp_path / "holdout.lock"
    res = ho.run_holdout(
        _prices(),
        UNIVERSE,
        led,
        HS,
        "snap",
        out,
        n_jobs=1,
        interpretation_path=tmp_path / "none.md",
        lock_file=lock,
    )
    assert lock.exists()
    assert res["h1"]["first"] >= pd.Timestamp(HS)  # H1 nur auf Hold-out-Zieldaten
    assert out.exists() and "H0" in out.read_text()
    assert len(led.records()) == 2
    assert res["h2"]["train_last_t1"] < pd.Timestamp(HS) <= res["h2"]["test_first_t0"]
    # Wiederholung: auch mit anderem Snapshot verweigert
    with pytest.raises(ho.HoldoutAlreadyUsed):
        ho.run_holdout(_prices(), UNIVERSE, led, HS, "other", out, n_jobs=1, lock_file=lock)
    # Sperrdatei allein genügt (z. B. Ledger gelöscht)
    with pytest.raises(ho.HoldoutAlreadyUsed):
        ho.run_holdout(
            _prices(),
            UNIVERSE,
            Ledger(tmp_path / "new.jsonl"),
            HS,
            "snap",
            out,
            n_jobs=1,
            lock_file=lock,
        )
    assert len(led.records()) == 2
    assert [r["family"] for r in led.records()] == ["holdout_v1", "holdout_v1"]


def test_missing_preregistered_symbol_raises(monkeypatch):
    with pytest.raises(ValueError, match="fehlen"):
        ho.evaluate_h1(_prices(), pd.Timestamp(HS))


def ho_fake_vol(r):
    r = r.dropna()
    ew = (r**2).ewm(alpha=0.06, adjust=False).mean().shift(1)
    fc = pd.DataFrame({"realized": r**2, "garch": ew, "gjr": ew * 1.01, "ewma": ew, "hist21": ew})
    return fc.dropna()
