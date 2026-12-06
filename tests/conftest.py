import numpy as np
import pandas as pd
import pytest


def make_price_frame(n: int = 1500, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """Synthetischer Random Walk eines Symbols (nicht vorhersagbar)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n)
    ret = rng.normal(drift, 0.01, n)
    ret[0] = 0.0
    close = 100 * np.cumprod(1 + ret)
    volume = rng.lognormal(15, 0.3, n)
    return pd.DataFrame(
        {"ret": ret, "close": close, "adj_close": close, "volume": volume}, index=idx
    )


@pytest.fixture
def price_frame() -> pd.DataFrame:
    return make_price_frame()
