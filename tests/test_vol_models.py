"""Volatilitätsprognosen: Kausalität, Ausrichtung, Sensitivität der Auswertung."""

import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH, Normal, ZeroMean

from quant.models.vol.evaluate import diebold_mariano, vol_evaluation, vol_forecasts


def _garch_returns(n=2400, seed=1):
    """Simulierter GJR-GARCH-Prozess (bekannte Wahrheit), reproduzierbar."""
    model = ZeroMean(
        None, volatility=GARCH(p=1, o=1, q=1), distribution=Normal(seed=np.random.default_rng(seed))
    )
    data = model.simulate([0.02, 0.05, 0.08, 0.88], n, burn=500)
    idx = pd.bdate_range("2005-01-03", periods=n)
    return pd.Series(data["data"].to_numpy() / 100, index=idx)


@pytest.fixture(scope="module")
def garch_ret():
    return _garch_returns()


@pytest.fixture(scope="module")
def garch_fc(garch_ret):
    return vol_forecasts(garch_ret, min_train=1000, refit_every=100)


def test_alignment(garch_ret, garch_fc):
    assert np.allclose(garch_fc["realized"], garch_ret.loc[garch_fc.index] ** 2)
    # EWMA-Prognose für t+1 = EWMA-Stand nach Schluss t
    ew = (garch_ret**2).ewm(alpha=0.06, adjust=False).mean().shift(1)
    assert np.allclose(garch_fc["ewma"], ew.loc[garch_fc.index])
    assert (garch_fc.drop(columns="realized") > 0).all().all()


def test_no_lookahead(garch_ret, garch_fc):
    """Prognosen bis zum Abschnitt dürfen sich nicht ändern, wenn die Zukunft fehlt."""
    cut = 1700
    part = vol_forecasts(garch_ret.iloc[:cut], min_train=1000, refit_every=100)
    full = garch_fc.loc[part.index]
    pd.testing.assert_frame_equal(part, full, rtol=1e-6)


def test_garch_beats_naive_on_garch_data(garch_fc):
    """Sensitivität: Auf echten GARCH-Daten muss GJR/GARCH hist21 klar schlagen."""
    ev = vol_evaluation(garch_fc)
    assert ev.loc["gjr", "qlike"] < ev.loc["hist21", "qlike"]
    assert ev.loc["garch", "qlike"] < ev.loc["hist21", "qlike"]
    assert ev.loc["gjr", "qlike"] <= ev.loc["ewma", "qlike"]


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(1.0, 1, 2000))
    b = a + 0.2  # b systematisch schlechter
    stat, p = diebold_mariano(a, b)
    assert stat < 0 and p < 1e-6
    stat0, p0 = diebold_mariano(a, a)
    assert np.isnan(stat0) and np.isnan(p0)
    c = pd.Series(rng.normal(1.0, 1, 2000))
    _, p_null = diebold_mariano(a, c)
    assert p_null > 0.001


def test_garch_forecast_matches_manual_reference(garch_ret, garch_fc):
    """Referenz: Fit nur auf r[:k], Varianzrekursion von Hand bis Ursprung k-1+j,
    Prognose für das Zieldatum k+j. Prüft die Ausrichtung Ursprung → Ziel unabhängig."""
    from arch import arch_model

    k, j = 1100, 7  # 1100 ist Refit-Punkt bei min_train=1000, refit_every=100
    y = garch_ret * 100
    res = arch_model(y, mean="Constant", vol="GARCH", p=1, o=0, q=1, rescale=False).fit(
        last_obs=k, disp="off"
    )
    mu, omega, alpha, beta = res.params[["mu", "omega", "alpha[1]", "beta[1]"]]
    sigma2 = res.conditional_volatility.iloc[:k] ** 2  # in-sample bis k-1
    eps = (y - mu).to_numpy()
    s2 = sigma2.iloc[-1]
    # Rekursion: sigma²_{t+1} = omega + alpha eps_t² + beta sigma²_t, ab t = k-1
    for t in range(k - 1, k + j):
        s2_next = omega + alpha * eps[t] ** 2 + beta * s2
        s2 = s2_next
    target_date = garch_ret.index[k + j]
    assert garch_fc.loc[target_date, "garch"] == pytest.approx(s2 / 1e4, rel=1e-6)
