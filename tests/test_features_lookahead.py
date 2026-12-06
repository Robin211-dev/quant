"""Pflicht-Eigentest 2: Look-ahead.

Für jedes registrierte Feature f und jeden Abschnittszeitpunkt c muss gelten:
f(daten[:c]) == f(daten)[:c]. Ein Feature, das die Zukunft nutzt, ändert sich,
wenn die Zukunft abgeschnitten wird.
"""

import numpy as np
import pandas as pd
import pytest

from quant.features import REGISTRY, compute_features
from quant.features.labels import forward_return

CUTOFFS = [260, 400, 777, 1100, 1499]


def assert_causal(fn, df: pd.DataFrame) -> None:
    full = fn(df)
    for c in CUTOFFS:
        part = fn(df.iloc[:c])
        pd.testing.assert_series_equal(
            part, full.iloc[:c], check_exact=False, rtol=1e-10, atol=1e-14, check_names=False
        )


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_registered_feature_is_causal(name, price_frame):
    assert_causal(REGISTRY[name], price_frame)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_feature_not_trivially_empty(name, price_frame):
    s = REGISTRY[name](price_frame)
    assert s.notna().sum() > len(price_frame) // 2, "Feature fast nur NaN"
    assert np.isfinite(s.dropna()).all()


@pytest.mark.parametrize(
    "leaky",
    [
        lambda df: df["ret"].shift(-1),  # morgige Rendite
        lambda df: df["ret"].rolling(21, center=True).mean(),  # zentriertes Fenster
        lambda df: df["ret"] - df["ret"].mean(),  # Gesamtmittel (Normalisierung mit Zukunft)
        lambda df: forward_return(df["ret"], 5),  # Label als Feature
    ],
)
def test_checker_detects_leaky_features(leaky, price_frame):
    """Sensitivität: der Test muss echte Leaks finden, sonst ist er wertlos."""
    with pytest.raises(AssertionError):
        assert_causal(leaky, price_frame)


def test_compute_features_shape(price_frame):
    feats = compute_features(price_frame)
    assert list(feats.columns) == list(REGISTRY)
    assert feats.index.equals(price_frame.index)
