import numpy as np
import pandas as pd
import pytest

from quant.reporting import baselines
from quant.validation.ledger import Ledger

SYMS = ["AAA", "BBB"]
UNIVERSE = [
    {
        "symbol": s,
        "name": s,
        "group": "us_etf",
        "survivorship": "low",
        "cost_profile": "us_etf",
        "calendar": "XNYS",
    }
    for s in SYMS
]


def _prices() -> pd.DataFrame:
    frames = []
    for i, s in enumerate(SYMS):
        rng = np.random.default_rng(i)
        idx = pd.bdate_range("2010-01-04", periods=900)
        ret = rng.normal(0.0003, 0.01, len(idx))
        ret[0] = np.nan
        price = 100 * np.cumprod(1 + np.nan_to_num(ret))
        frames.append(pd.DataFrame({"date": idx, "symbol": s, "adj_close": price, "ret": ret}))
    return pd.concat(frames, ignore_index=True)


def _fake_forecasts(ret, **kw):
    r2 = ret**2
    return pd.DataFrame(
        {
            "realized": r2,
            **{
                m: r2.rolling(20).mean().shift(1) + k * 1e-6
                for k, m in enumerate(baselines.VOL_MODELS)
            },
        }
    )


def _fake_eval(fc):
    rows = {
        m: {
            "qlike": 1.0 + k,
            "mse": 1e-8,
            "dm_stat_vs_ewma": 0.0 if m == "ewma" else -2.5,
            "dm_pvalue_vs_ewma": 1.0 if m == "ewma" else 0.01,
            "n_obs": len(fc),
        }
        for k, m in enumerate(baselines.VOL_MODELS)
    }
    return pd.DataFrame(rows).T


@pytest.fixture
def env(monkeypatch):
    calls = []

    def fake_load(include_holdout=False, **kw):
        calls.append(include_holdout)
        return _prices()

    monkeypatch.setattr(baselines, "load_prices", fake_load)
    monkeypatch.setattr(baselines, "load_universe", lambda: UNIVERSE)
    monkeypatch.setattr(baselines, "_snapshot_id", lambda: "snap-test")
    monkeypatch.setattr(baselines, "_vol_funcs", lambda: (_fake_forecasts, _fake_eval))
    return calls


def test_report_and_dedupe(env, tmp_path, monkeypatch):
    interp = tmp_path / "interp.md"
    interp.write_text("snapshot: anderer-stand\nEinordnung (Test)\n", encoding="utf-8")
    monkeypatch.setattr(baselines, "INTERPRETATION", interp)
    led, out = tmp_path / "ledger.jsonl", tmp_path / "baselines.md"
    res = baselines.build_baselines_report(led, out, n_jobs=1)
    text = out.read_text(encoding="utf-8")
    assert "## Einordnung" in text
    # Einordnung gilt für einen anderen Datenstand → deutlicher Warnhinweis
    assert "Achtung" in text and "snap-test" in text
    assert "snap-test" in text
    for s in SYMS:
        assert f"| {s} | buy_and_hold |" in text
    assert env == [False]  # nie Hold-out
    r = res["results"]
    assert set(r["symbol"]) == set(SYMS)
    assert (r[r["strategy"] == "sma_cross_50_200"]["n_family"] == 12).all()
    assert (r[r["strategy"] == "buy_and_hold"]["n_family"] == 2).all()
    assert len(res["pbo"]) == 2
    assert res["vol_summary"]["garch_beats"] == 2
    n = len(Ledger(led).records())
    assert n == 2 + 12 + 8
    baselines.build_baselines_report(led, out, n_jobs=1)
    assert len(Ledger(led).records()) == n


def test_robustness_cash_and_lag():
    import numpy as np
    import pandas as pd

    from quant.backtest.engine import CostModel
    from quant.reporting import baselines as bl

    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    ret = pd.Series(rng.normal(0.0003, 0.01, len(idx)), index=idx)
    flat = pd.Series(0.0, index=idx)
    run = {
        "info": {"group": "g", "currency": "USD"},
        "ret": ret,
        "cost": CostModel(0.0, 0.0),
        "targets": {bl.BH: pd.Series(1.0, index=idx), "flat": flat},
    }
    cash = pd.Series(0.0002, index=idx)
    rb = bl._robustness({"X": run}, cash)
    row = rb.iloc[0]
    assert np.isnan(row["sr_base"])  # immer flat → Rendite 0, Sharpe undefiniert
    # mit Zins: konstante positive Rendite (bis auf den ersten Tag) → sehr hohe Sharpe
    assert row["sr_cash"] > 10
    # EUR-Titel bekommen keinen USD-Zins
    run["info"]["currency"] = "EUR"
    assert np.isnan(bl._robustness({"X": run}, cash).iloc[0]["sr_cash"])
    assert any("lag=1" in line for line in bl._render_robustness(rb, True))
