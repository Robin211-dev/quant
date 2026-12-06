import numpy as np
import pytest

from conftest import make_price_frame
from quant.backtest.strategies import RULES, buy_and_hold

CUTOFFS = [260, 400, 777, 1100, 1499]


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule_is_causal_and_binary(name):
    fn, params = RULES[name]
    price = make_price_frame()["adj_close"]
    full = fn(price, **params)
    assert set(np.unique(full)) <= {0.0, 1.0}
    assert full.notna().all()
    for c in CUTOFFS:
        part = fn(price.iloc[:c], **params)
        assert part.equals(full.iloc[:c])


@pytest.mark.parametrize("name", sorted(RULES))
def test_warmup_is_flat(name):
    fn, params = RULES[name]
    price = make_price_frame()["adj_close"]
    sig = fn(price, **params)
    assert (sig.iloc[:49] == 0).all()


def test_buy_and_hold():
    price = make_price_frame(50)["adj_close"]
    assert (buy_and_hold(price) == 1.0).all()


def test_uptrend_is_long():
    price = make_price_frame(400, drift=0.01)["adj_close"]
    fn, params = RULES["price_above_sma_50"]
    assert fn(price, **params).iloc[-1] == 1.0
