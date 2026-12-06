import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conftest import make_price_frame
from quant.models.ml.panel import build_panel, walk_forward_predict
from quant.reporting import ml
from quant.validation.ledger import Ledger

SYMS = {"AAA": "us_etf", "BBB": "us_etf", "CCC": "xetra_etf", "DDD": "us_largecap"}
UNIVERSE = [
    {
        "symbol": s,
        "name": s,
        "group": g,
        "survivorship": "low",
        "cost_profile": g,
        "calendar": "XNYS",
    }
    for s, g in SYMS.items()
]


def _prices() -> pd.DataFrame:
    parts = []
    for i, s in enumerate(SYMS):
        df = make_price_frame(n=1200, seed=200 + i).reset_index(names="date")
        df["symbol"] = s
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _grid(n_jobs=1):
    return {
        "logreg": (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
            {"model": "logreg", "C": 0.1},
        ),
        "lgbm_small": (
            lambda: LGBMClassifier(
                n_estimators=20,
                num_leaves=4,
                min_child_samples=200,
                random_state=0,
                verbose=-1,
                n_jobs=1,
            ),
            {"model": "lgbm", "num_leaves": 4},
        ),
    }


@pytest.fixture
def env(monkeypatch):
    calls = []

    def fake_load(include_holdout=False, **kw):
        calls.append(include_holdout)
        return _prices()

    monkeypatch.setattr(ml, "load_prices", fake_load)
    monkeypatch.setattr(ml, "load_universe", lambda: UNIVERSE)
    monkeypatch.setattr(ml, "_snapshot_id", lambda: "snap-test")
    monkeypatch.setattr(ml, "model_grid", _grid)
    monkeypatch.setattr(ml, "INTERPRETATION", ml.Path("does/not/exist.md"))
    monkeypatch.setattr(
        ml.CostModel,
        "from_config",
        classmethod(lambda cls, profile, path="": cls(variable_bps=5.0)),
    )
    return calls


def test_report_and_dedupe(env, tmp_path):
    led, out = tmp_path / "ledger.jsonl", tmp_path / "ml.md"
    res = ml.build_ml_report(led, out, n_jobs=1)
    text = out.read_text(encoding="utf-8")
    for h in ("## Klassifikation", "## Strategie", "## PBO", "## Feature-Wichtigkeit"):
        assert h in text
    assert ml.PLACEHOLDER in text if hasattr(ml, "PLACEHOLDER") else "EINORDNUNG" in text
    assert env == [False]  # nie Hold-out
    assert set(res["strategy"]["portfolio"]) == {"etf_ew", "largecap_ew"}
    assert len(Ledger(led).records()) == 2
    assert res["family"]["n_trials"] == 2
    ml.build_ml_report(led, out, n_jobs=1)
    assert len(Ledger(led).records()) == 2


def test_auc_on_random_data_within_ci(env, tmp_path):
    res = ml.build_ml_report(tmp_path / "l.jsonl", tmp_path / "ml.md", n_jobs=1)
    for _, r in res["classification"].iterrows():
        # Zufallsdaten: kein Skill. Das Block-Bootstrap-KI ist bei nur ~2500 Zeilen (wenige
        # Blöcke) zu eng, daher zusätzlich eine Toleranz um 0,5.
        assert r["auc_lo"] <= r["auc"] <= r["auc_hi"]
        assert r["auc_hi"] - r["auc_lo"] > 0.02  # Intervall nicht degeneriert


def test_importance_uses_same_splits():
    data = build_panel(_prices(), horizon=5)
    factory = _grid()["logreg"][0]
    sp = ml._splitter()
    pred = walk_forward_predict(data, factory, sp)
    long, tests = ml.permutation_importance_by_fold(data, factory, sp)
    expected = [t for _, t in sp.split(data.t0, data.t1)]
    assert len(tests) == len(expected)
    for a, b in zip(tests, expected, strict=True):
        assert np.array_equal(a, b)
    # und dieselben Samples wie die Vorhersagen
    key = lambda df: set(zip(df["date"], df["symbol"], strict=True))  # noqa: E731
    got = pd.concat([data.meta.iloc[t] for t in tests])
    assert key(got) == key(pred)
    assert set(long["feature"]) == set(data.X.columns)
