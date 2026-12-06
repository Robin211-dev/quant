from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from quant.data.clean import build_aux, build_processed
from quant.data.load import cash_rate_daily_usd, fx_eurusd, load_aux
from quant.data.quality import check_aux
from quant.data.store import RawStore
from test_data_store_clean import T0, UNIVERSE, make_df


def _setup(tmp_path):
    store = RawStore(tmp_path / "data", clock=lambda: T0)
    for sym in ("AAA", "BBB", "EURUSD=X", "^IRX"):
        df = make_df(seed=1)
        if sym == "^IRX":
            df[["open", "high", "low", "close", "adj_close"]] = 4.0
        if sym != "AAA" and sym != "BBB":
            df["volume"] = 0.0
        store.write(df, "yfinance", sym, {})
    return store


def test_aux_separate_and_snapshot_id_unchanged(tmp_path):
    store = _setup(tmp_path)
    out = tmp_path / "proc"
    res = build_processed(store, UNIVERSE, out_dir=out)
    prices_bytes = (out / "prices.parquet").read_bytes()
    snap_bytes = (out / "snapshot.json").read_bytes()
    aux = build_aux(store, ["EURUSD=X", "^IRX"], out_dir=out)
    assert aux is not None and aux["aux_snapshot_id"] != res["snapshot_id"]
    assert (out / "prices.parquet").read_bytes() == prices_bytes
    assert (out / "snapshot.json").read_bytes() == snap_bytes
    p = pd.read_parquet(out / "prices.parquet")
    assert set(p["symbol"]) == {"AAA", "BBB"}
    a = load_aux(path=out / "aux.parquet")
    assert list(a.columns) == ["date", "symbol", "close"]
    assert set(a["symbol"]) == {"EURUSD=X", "^IRX"}
    # deterministisch
    h1 = hashlib.sha256((out / "aux.parquet").read_bytes()).hexdigest()
    build_aux(store, ["^IRX", "EURUSD=X"], out_dir=out)
    assert hashlib.sha256((out / "aux.parquet").read_bytes()).hexdigest() == h1
    assert build_aux(store, ["NOPE"], out_dir=tmp_path / "x") is None


def test_fx_and_cash_rate(tmp_path):
    store = _setup(tmp_path)
    out = tmp_path / "proc"
    build_aux(store, ["EURUSD=X", "^IRX"], out_dir=out)
    path = out / "aux.parquet"
    fx = fx_eurusd(path)
    assert isinstance(fx.index, pd.DatetimeIndex) and len(fx) > 0
    r = cash_rate_daily_usd(path)
    assert r.iloc[0] == pytest.approx((1 + 4.0 / 100) ** (1 / 252) - 1)
    assert (r == r.iloc[0]).all()


def test_check_aux_no_volume_checks():
    df = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=30), "close": 1.1})
    df.loc[10, "close"] = float("nan")
    df = df.drop(index=range(15, 24))
    f = check_aux(df)
    kinds = {x["check"] for x in f}
    assert "nan_price" in kinds and "gap" in kinds and "zero_volume" not in kinds
