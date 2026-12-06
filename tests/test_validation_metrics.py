"""Kennzahlen: PSR/DSR/PBO/MDD, inkl. Pflicht-Eigentest 4 (DSR-Verhalten unter
Mehrfachtests) und Kreuzprüfung gegen purgedcv."""

import numpy as np
import pytest
from purgedcv import deflated_sharpe_ratio as pcv_dsr
from purgedcv import probabilistic_sharpe_ratio as pcv_psr

from quant.validation.metrics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    holm_reject,
    max_drawdown,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
    sharpe,
    sharpe_difference_test,
    summarize,
)


def test_sharpe_basic():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1))
    assert sharpe(r, 252) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert np.isnan(sharpe([0.01]))


def test_psr_properties():
    assert probabilistic_sharpe_ratio(0.05, 1000, sr_benchmark=0.05) == pytest.approx(0.5)
    assert probabilistic_sharpe_ratio(0.05, 2000) > probabilistic_sharpe_ratio(0.05, 200)
    # negative Schiefe / dicke Ränder senken die Sicherheit bei positiver SR
    assert probabilistic_sharpe_ratio(0.1, 500, skew=-2, kurtosis=10) < probabilistic_sharpe_ratio(
        0.1, 500
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_psr_dsr_match_purgedcv(seed):
    rng = np.random.default_rng(seed)
    r = rng.standard_t(5, 800) * 0.01 + 0.0005
    m = return_moments(r)
    ours = probabilistic_sharpe_ratio(m["sr"], m["n_obs"], m["skew"], m["kurtosis"])
    assert ours == pytest.approx(pcv_psr(r, 0.0), abs=2e-3)
    ours_d = deflated_sharpe_ratio(m["sr"], m["n_obs"], 25, 0.002, m["skew"], m["kurtosis"])
    assert ours_d == pytest.approx(pcv_dsr(r, 25, 0.002), abs=2e-3)


@pytest.mark.parametrize("n_trials", [10, 100, 1000])
def test_expected_max_sharpe_matches_monte_carlo(n_trials):
    """Die Näherung des False-Strategy-Theorems gegen Simulation (Toleranz 5 %)."""
    rng = np.random.default_rng(7)
    sd = 0.04
    sims = rng.normal(0, sd, size=(20000, n_trials)).max(axis=1).mean()
    assert expected_max_sharpe(n_trials, sd**2) == pytest.approx(sims, rel=0.05)


def _best_of_random(n_trials, n_obs, rng):
    rets = rng.normal(0, 0.01, size=(n_obs, n_trials))
    srs = rets.mean(axis=0) / rets.std(axis=0, ddof=1)
    best = int(np.argmax(srs))
    m = return_moments(rets[:, best])
    var = float(np.var(srs, ddof=1)) if n_trials > 1 else 0.0
    naive = probabilistic_sharpe_ratio(m["sr"], n_obs, m["skew"], m["kurtosis"])
    dsr = deflated_sharpe_ratio(m["sr"], n_obs, n_trials, var, m["skew"], m["kurtosis"])
    return naive, dsr


def test_dsr_does_not_improve_with_more_trials_on_noise():
    """Pflicht-Eigentest 4.

    Zufallsstrategien ohne Skill: Wählt man die beste von N, steigt der naive PSR mit N
    (Selektionseffekt – Beweis, dass der Test sensibel ist). Der DSR darf dagegen mit N
    NICHT steigen, und die Rate falscher „Entdeckungen" (DSR > 0.95) muss nahe dem
    nominellen Niveau von 5 % bleiben.
    """
    rng = np.random.default_rng(20261205)
    reps, n_obs = 300, 500
    naive_mean, dsr_mean, false_pos = {}, {}, {}
    for n in [1, 10, 50, 200]:
        res = np.array([_best_of_random(n, n_obs, rng) for _ in range(reps)])
        naive_mean[n] = res[:, 0].mean()
        dsr_mean[n] = res[:, 1].mean()
        false_pos[n] = (res[:, 1] > 0.95).mean()
    # Sensitivität: naive Bewertung wird mit mehr Versuchen „besser"
    assert naive_mean[200] > naive_mean[10] > naive_mean[1] + 0.2
    assert naive_mean[200] > 0.95
    # DSR: kein Anstieg mit N (Toleranz für Simulationsrauschen)
    for n in [10, 50, 200]:
        assert dsr_mean[n] <= dsr_mean[1] + 0.05, (n, dsr_mean)
    # Fehlerrate erster Art etwa nominell (binomiale Streuung bei 300 Wiederholungen ~1.3 %)
    for n, fp in false_pos.items():
        assert fp <= 0.10, (n, false_pos)


def test_dsr_with_one_trial_equals_psr():
    assert deflated_sharpe_ratio(0.05, 500, 1, 0.01) == pytest.approx(
        probabilistic_sharpe_ratio(0.05, 500)
    )


def test_max_drawdown():
    r = [0.1, -0.5, 0.2]
    # Vermögen 1.1 → 0.55 → 0.66; Drawdown vom Hoch 1.1 auf 0.55 = -50 %
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert max_drawdown([0.01, 0.01]) == 0.0


def test_pbo_random_strategies_near_half():
    rng = np.random.default_rng(3)
    perf = rng.normal(0, 0.01, size=(2000, 30))
    res = probability_of_backtest_overfitting(perf, n_splits=10)
    assert 0.3 <= res["pbo"] <= 0.7
    assert res["n_combinations"] == 252


def test_pbo_low_with_real_edge():
    rng = np.random.default_rng(4)
    perf = rng.normal(0, 0.01, size=(2000, 30))
    perf[:, 5] += 0.003  # eine Strategie mit echtem Vorteil (SR ≈ 0.3 pro Tag)
    res = probability_of_backtest_overfitting(perf, n_splits=10)
    assert res["pbo"] < 0.05


def test_summarize_contains_required_fields():
    rng = np.random.default_rng(5)
    s = summarize(rng.normal(0.0003, 0.01, 1000), n_trials=10, sr_variance=0.001)
    for key in ("sharpe_ann", "psr_0", "dsr", "n_trials", "max_drawdown", "sr_period"):
        assert key in s
    assert s["dsr"] <= s["psr_0"]


def test_sharpe_difference_null_and_alternative():
    rng = np.random.default_rng(8)
    common = rng.normal(0, 0.01, 5000)
    a = common + rng.normal(0.0004, 0.005, 5000)
    b = common + rng.normal(0.0004, 0.005, 5000)
    assert sharpe_difference_test(a, b)["p"] > 0.01  # gleiche wahre SR
    c = common + rng.normal(0.0020, 0.005, 5000)
    res = sharpe_difference_test(c, b)
    assert res["z"] > 0 and res["p"] < 1e-4
    # Kalibrierung unter H0: Ablehnungsrate ≈ 5 %
    rej = [
        sharpe_difference_test(rng.normal(0.0003, 0.01, 1000), rng.normal(0.0003, 0.01, 1000))["p"]
        < 0.05
        for _ in range(400)
    ]
    assert 0.02 <= np.mean(rej) <= 0.09


def test_holm_reject():
    assert holm_reject([0.001, 0.02, 0.04, 0.5]).tolist() == [True, False, False, False]
    assert holm_reject([0.001, 0.01, 0.2]).tolist() == [True, True, False]
