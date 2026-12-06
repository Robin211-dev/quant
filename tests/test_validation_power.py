import math

import numpy as np
import pytest

from quant.validation.power import days_for_sharpe, n_for_hit_rate, n_for_mean


def test_hit_rate_reference():
    # Handrechnung: za=1.6449, zb=0.8416; (1.6449*0.5 + 0.8416*sqrt(.2475))/0.05 → n≈617
    za, zb = 1.6448536269514722, 0.8416212335729143
    exp = math.ceil(((za * 0.5 + zb * math.sqrt(0.55 * 0.45)) / 0.05) ** 2)
    assert n_for_hit_rate(0.55) == exp
    assert 600 < exp < 640


def test_mean_and_sharpe():
    assert n_for_mean(0.1, 1.0) == math.ceil(((1.6448536269514722 + 0.8416212335729143) * 10) ** 2)
    d = days_for_sharpe(0.5)
    assert 6000 < d < 6500  # ~25 Jahre für SR 0,5 p.a.
    assert days_for_sharpe(1.0) < d


def test_power_by_simulation():
    """Mit n aus n_for_mean wird H0 in ≈80 % der Simulationen verworfen."""
    rng = np.random.default_rng(0)
    n = n_for_mean(0.2, 1.0)
    rej = 0
    for _ in range(2000):
        x = rng.normal(0.2, 1.0, n)
        rej += x.mean() / (x.std(ddof=1) / math.sqrt(n)) > 1.6448536269514722
    assert 0.76 < rej / 2000 < 0.84


@pytest.mark.parametrize("bad", [(0.5, 0.5), (1.2, 0.5)])
def test_invalid(bad):
    with pytest.raises(ValueError):
        n_for_hit_rate(*bad)


def test_sharpe_diff_power_by_simulation():
    """Mit n aus days_for_sharpe_diff verwirft der Memmel-Test (einseitig) ≈ 80 %."""
    from quant.validation.metrics import sharpe_difference_test
    from quant.validation.power import days_for_sharpe_diff

    rng = np.random.default_rng(3)
    sa, sb, rho = 1.6, 0.6, 0.6  # p.a.
    n = days_for_sharpe_diff(sa, sb, rho)
    mu_a, mu_b = sa / math.sqrt(252) * 0.01, sb / math.sqrt(252) * 0.01
    cov = np.array([[1, rho], [rho, 1]]) * 1e-4
    rej = 0
    for _ in range(400):
        x = rng.multivariate_normal([mu_a, mu_b], cov, n)
        r = sharpe_difference_test(x[:, 0], x[:, 1])
        rej += r["z"] > 1.6448536269514722
    assert 0.72 < rej / 400 < 0.88
    # Korrelation verkürzt den nötigen Zeitraum stark
    assert days_for_sharpe_diff(sa, sb, 0.95) < days_for_sharpe_diff(sa, sb, 0.0) / 5
