"""Pflicht-Eigentest 1: Leakage.

Auf einem Random Walk (nicht vorhersagbar) darf ein Modell bei korrekter Validierung
(Purged K-Fold mit Embargo, Walk-forward) keinen Out-of-Sample-Vorteil zeigen.
Naive zufällige K-Fold-CV muss dagegen künstliche „Skill" zeigen – sonst wäre der
Test nicht sensibel.

Mechanismus des Leaks: Labels mit Horizont h=20 überlappen, Features sind über
Nachbartage stark autokorreliert. Bei zufälligen Folds liegen fast identische
Nachbar-Samples mit fast identischem Label im Training.

Signifikanz: wegen der Überlappung ist die effektive Stichprobe ≈ n_test / h; der
Standardfehler der Trefferquote unter H0 ist daher 0.5 / sqrt(n_test / h).

Zusätzlich: Ein Datensatz mit echtem, kausalem Signal muss auch unter korrekter
Validierung als vorhersagbar erkannt werden (die Validierung „tötet" kein echtes
Signal).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from conftest import make_price_frame
from quant.features import compute_features
from quant.features.labels import direction
from quant.validation.splitters import PurgedKFold, WalkForward

H = 20
FEATURES = ["mom_5", "mom_21", "mom_63", "vol_21", "dist_ma_50", "ewma_vol"]


def _dataset(seed: int, n: int = 3000):
    df = make_price_frame(n=n, seed=seed)
    X = compute_features(df, FEATURES)
    y = direction(df["ret"], H)
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    pos = np.flatnonzero(ok.to_numpy())  # Positionen in der Original-Zeitachse
    return X.to_numpy(), y.to_numpy().astype(int), pos, pos + H


def _model(seed):
    return RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, max_features=2, n_jobs=4, random_state=seed
    )


def _oos_accuracy(X, y, splits, seed):
    hits, total = 0, 0
    for train, test in splits:
        m = _model(seed).fit(X[train], y[train])
        hits += int((m.predict(X[test]) == y[test]).sum())
        total += len(test)
    return hits / total, total


@pytest.mark.slow
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_random_walk_leakage(seed):
    X, y, t0, t1 = _dataset(seed)

    naive_acc, _ = _oos_accuracy(X, y, KFold(5, shuffle=True, random_state=seed).split(X), seed)
    purged_acc, n_p = _oos_accuracy(X, y, PurgedKFold(5, embargo=H).split(t0, t1), seed)
    wf_acc, n_wf = _oos_accuracy(X, y, WalkForward(8, min_train_blocks=3).split(t0, t1), seed)

    base = max(y.mean(), 1 - y.mean())  # Mehrheitsklasse als Referenz

    def se(n):
        return 0.5 / np.sqrt(n / H)

    # 1) Sensitivität: naive CV zeigt deutliche Schein-Skill
    assert naive_acc > base + 0.10, (naive_acc, base)
    # 2) korrekte Validierung: kein Vorteil über 3 effektive Standardfehler
    assert purged_acc < 0.5 + 3 * se(n_p), (purged_acc, se(n_p))
    assert wf_acc < 0.5 + 3 * se(n_wf), (wf_acc, se(n_wf))
    # 3) Abstand naive vs. korrekt ist groß
    assert naive_acc - purged_acc > 0.10


def _signal_dataset(seed: int, n: int = 3000):
    """Kausales Signal: x_t (AR(1), beobachtbar bis t) treibt ret_{t+1}."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + rng.normal()
    ret = np.zeros(n)
    ret[1:] = 0.004 * x[:-1] / x.std() + rng.normal(0, 0.01, n - 1)
    idx = pd.bdate_range("2010-01-04", periods=n)
    s_ret = pd.Series(ret, index=idx)
    y = direction(s_ret, 1)
    X = pd.DataFrame({"x": x, "mom_5": s_ret.rolling(5).sum()}, index=idx)
    ok = X.notna().all(axis=1) & y.notna()
    pos = np.flatnonzero(ok.to_numpy())
    return X[ok].to_numpy(), y[ok].to_numpy().astype(int), pos, pos + 1


@pytest.mark.slow
def test_real_signal_is_detected_under_proper_validation():
    X, y, t0, t1 = _signal_dataset(5)
    acc, n = _oos_accuracy(X, y, WalkForward(8, min_train_blocks=3).split(t0, t1), seed=5)
    assert acc > 0.5 + 4 * 0.5 / np.sqrt(n), acc
