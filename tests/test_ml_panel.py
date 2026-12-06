"""M4: Panel-Aufbau ohne Look-ahead und Walk-forward ohne Schein-Skill auf Zufallsdaten."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from conftest import make_price_frame
from quant.models.ml.models import model_grid
from quant.models.ml.panel import (
    auc_ci_effective,
    build_panel,
    positions_from_proba,
    walk_forward_predict,
)
from quant.validation.splitters import WalkForward

H = 5


def _prices(n=1800, symbols=("AAA", "BBB", "CCC", "DDD")):
    parts = []
    for i, sym in enumerate(symbols):
        df = make_price_frame(n=n, seed=100 + i).reset_index(names="date")
        df["symbol"] = sym
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def panel():
    return build_panel(_prices(), horizon=H)


def test_panel_ordering_and_label_times(panel):
    assert np.all(np.diff(panel.t0.astype("int64")) >= 0)
    assert np.all(panel.t1 > panel.t0)
    assert set(np.unique(panel.y)) <= {0, 1}
    assert panel.X.notna().all().all()


def test_ret_next_is_next_day_return():
    prices = _prices(n=400, symbols=("AAA",))
    p = build_panel(prices, horizon=H)
    s = prices.set_index("date")["ret"]
    nxt = s.shift(-1)
    assert np.allclose(p.meta["ret_next"].to_numpy(), nxt.loc[p.meta["date"]].to_numpy())


def test_panel_features_unchanged_when_future_removed():
    prices = _prices()
    full = build_panel(prices, horizon=H)
    cut = prices["date"].sort_values().unique()[1200]
    part = build_panel(prices[prices["date"] < cut], horizon=H)
    key_full = full.meta[["date", "symbol"]].assign(i=range(len(full.meta)))
    key_part = part.meta[["date", "symbol"]].assign(j=range(len(part.meta)))
    m = key_part.merge(key_full, on=["date", "symbol"])
    assert len(m) == len(part.meta)  # jede Zeile des gekürzten Panels existiert im vollen
    np.testing.assert_allclose(
        part.X.to_numpy()[m["j"]], full.X.to_numpy()[m["i"]], rtol=1e-10, atol=1e-14
    )
    assert np.array_equal(part.y[m["j"]], full.y[m["i"]])


@pytest.mark.slow
@pytest.mark.parametrize("name", ["logreg", "lgbm_small", "lgbm_large"])
def test_no_skill_on_random_walk_panel(panel, name):
    factory, _ = model_grid(n_jobs=2)[name]
    pred = walk_forward_predict(panel, factory, WalkForward(n_blocks=8, min_train_blocks=3))
    auc = roc_auc_score(pred["y"], pred["proba"])
    # effektive Stichprobe ≈ n / h (überlappende Labels); SE(AUC) unter H0 ≈ sqrt(1/(3 n_eff))
    n_eff = len(pred) / H
    assert abs(auc - 0.5) < 3 * np.sqrt(1 / (3 * n_eff)), auc
    # Train-Basisrate wird nur aus Vergangenheit bestimmt
    assert (pred["train_end"] < pred["date"]).all()


def _dependent_null_sample(rng, n_days=1500, n_sym=5, h=H):
    """H0-Daten mit realistischer Abhängigkeit: überlappende Labels (Summe über h Tage)
    mit gemeinsamem Marktfaktor, autokorrelierte Prognosen – aber unabhängig vom Label."""
    market = rng.normal(size=n_days + h)
    ys, ps, ds = [], [], []
    for _ in range(n_sym):
        noise = 0.7 * market + 0.7 * rng.normal(size=n_days + h)
        fwd = np.convolve(noise, np.ones(h), "valid")[1 : n_days + 1]
        x = np.zeros(n_days)
        e = rng.normal(size=n_days)
        for t in range(1, n_days):
            x[t] = 0.95 * x[t - 1] + e[t]
        ys.append((fwd > 0).astype(int))
        ps.append(1 / (1 + np.exp(-x)))
        ds.append(np.arange(n_days))
    order = np.argsort(np.concatenate(ds), kind="stable")
    return (
        np.concatenate(ys)[order],
        np.concatenate(ps)[order],
        np.concatenate(ds)[order],
    )


@pytest.mark.slow
def test_auc_ci_coverage_under_dependence():
    """Das 95-%-Intervall muss 0,5 unter H0 in den allermeisten Fällen überdecken.
    (Die frühere zeilenbasierte Variante war bei wenigen Symbolen deutlich zu eng.)"""
    rng = np.random.default_rng(1)
    covered = []
    for _ in range(60):
        y, p, d = _dependent_null_sample(rng)
        _, lo, hi = auc_ci_effective(y, p, d, H, n_boot=150, seed=int(rng.integers(1e9)))
        covered.append(lo <= 0.5 <= hi)
    assert np.mean(covered) >= 0.85, np.mean(covered)


def test_positions_from_proba():
    pred = pd.DataFrame({"proba": [0.4, 0.6, 0.55], "train_base_rate": [0.5, 0.5, 0.56]})
    assert positions_from_proba(pred).tolist() == [0.0, 1.0, 0.0]
