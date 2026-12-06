"""Pflicht-Eigentest 3: keine Überlappung zwischen Train und Test
(inkl. Label-Horizont und Embargo), plus Kreuzprüfung gegen purgedcv."""

from math import comb

import numpy as np
import pandas as pd
import pytest
from purgedcv.diagnostics import assert_no_temporal_leakage

from quant.validation.splitters import (
    CombinatorialPurgedCV,
    PurgedKFold,
    WalkForward,
    label_end_positions,
)

H = 10  # Label-Horizont
EMB = 5


def panel_times(n_dates=300, n_assets=4, horizon=H):
    """Panel: mehrere Zeilen je Datum, sortiert nach Datum."""
    dates = np.repeat(np.arange(n_dates), n_assets)
    return dates, dates + horizon


def assert_no_overlap(train, test, t0, t1, embargo=0):
    assert len(np.intersect1d(train, test)) == 0, "Zeile in Train und Test"
    assert len(np.intersect1d(t0[train], t0[test])) == 0, "Datum in Train und Test"
    # Label-Intervalle von Train dürfen keinen Testblock (inkl. Embargo danach) berühren
    tr0, tr1 = t0[train], t1[train]
    for lo, hi in _test_blocks(t0, t1, test):
        assert np.all((tr1 < lo) | (tr0 > hi + embargo)), "Purge/Embargo verletzt"


def _test_blocks(t0, t1, test):
    """Zusammenhängende Test-Zeitblöcke als (min t0, max t1)."""
    all_times = np.unique(t0)
    times = np.unique(t0[test])
    pos = np.searchsorted(all_times, times)
    segments = np.split(times, np.flatnonzero(np.diff(pos) > 1) + 1)
    out = []
    for seg in segments:
        rows = test[(t0[test] >= seg[0]) & (t0[test] <= seg[-1])]
        out.append((seg[0], t1[rows].max()))
    return out


SPLITTERS = [
    PurgedKFold(n_splits=5, embargo=EMB),
    WalkForward(n_blocks=8, min_train_blocks=2),
    WalkForward(n_blocks=8, min_train_blocks=2, max_train_blocks=3),
    CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo=EMB),
]


@pytest.mark.parametrize("splitter", SPLITTERS, ids=lambda s: type(s).__name__)
@pytest.mark.parametrize("panel", [False, True])
def test_no_train_test_overlap(splitter, panel):
    t0, t1 = panel_times() if panel else label_end_positions(500, H)
    n = 0
    for train, test in splitter.split(t0, t1):
        assert len(train) > 0 and len(test) > 0
        emb = getattr(splitter, "embargo", 0)
        assert_no_overlap(train, test, t0, t1, embargo=emb)
        # unabhängige Prüfung durch purgedcv (halboffene Intervalle [t0, t1))
        assert_no_temporal_leakage(
            train,
            test,
            pd.Series(pd.to_datetime(t0, unit="D")),
            pd.Series(pd.to_datetime(t1, unit="D")),
        )
        n += 1
    assert n > 0


def test_walk_forward_train_strictly_before_test():
    t0, t1 = label_end_positions(500, H)
    for train, test in WalkForward(n_blocks=10, min_train_blocks=3).split(t0, t1):
        assert t1[train].max() < t0[test].min()


def test_purge_actually_removes_samples():
    """Ohne Purge wären Train-Samples direkt am Testblock enthalten."""
    t0, t1 = label_end_positions(500, H)
    removed = []
    for train, test in PurgedKFold(n_splits=5, embargo=EMB).split(t0, t1):
        removed.append(500 - len(test) - len(train))
    # innere Folds verlieren H (vor dem Block) + H + EMB (danach)
    assert max(removed) >= 2 * H + EMB


def test_purged_kfold_covers_each_sample_once():
    t0, t1 = label_end_positions(500, H)
    tests = np.concatenate([te for _, te in PurgedKFold(5).split(t0, t1)])
    assert np.array_equal(np.sort(tests), np.arange(500))


def test_cpcv_counts_and_paths():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    t0, t1 = label_end_positions(600, H)
    splits = list(cv.split(t0, t1))
    assert len(splits) == comb(6, 2)
    assert cv.n_paths == 5
    paths = cv.path_assignment()
    assert paths.shape == (5, 6)
    # Jede Gruppe g ist in jedem Pfad genau einmal, und der zugewiesene Split testet g
    blocks = np.array_split(np.unique(t0), 6)
    for p in range(5):
        for g in range(6):
            _, test = splits[paths[p, g]]
            assert np.isin(blocks[g], t0[test]).all()
    # Jeder Split wird über alle Pfade genau k=2-mal verwendet
    assert np.all(np.bincount(paths.ravel(), minlength=len(splits)) == 2)


def test_input_validation():
    with pytest.raises(ValueError):
        list(PurgedKFold(3).split(np.array([2, 1, 3]), np.array([3, 2, 4])))
    with pytest.raises(ValueError):
        list(PurgedKFold(3).split(np.array([1, 2, 3]), np.array([0, 2, 4])))


def test_datetime_axis_requires_timedelta_embargo():
    t0 = np.arange("2020-01-01", "2020-03-01", dtype="datetime64[D]")
    t1 = t0 + np.timedelta64(5, "D")
    with pytest.raises(TypeError):
        list(PurgedKFold(3, embargo=5).split(t0, t1))
    splits = list(PurgedKFold(3, embargo=np.timedelta64(5, "D")).split(t0, t1))
    for train, test in splits:
        after = train[t0[train] > t1[test].max()]
        assert (t0[after] > t1[test].max() + np.timedelta64(5, "D")).all()
