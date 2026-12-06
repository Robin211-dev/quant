"""Zeitreihen-Splitter ohne Leakage: Walk-forward, Purged K-Fold mit Embargo, CPCV.

Konvention
-----------------------------
Jeder Sample *i* hat einen Beobachtungszeitpunkt ``t0[i]`` (Features nutzen Daten bis
einschließlich t0) und einen Label-Endzeitpunkt ``t1[i] >= t0[i]`` (das Label nutzt
Daten im Intervall (t0, t1]). Zeiten sind sortierbare Skalare (int-Positionen oder
datetime64). Mehrere Samples dürfen denselben Zeitpunkt haben (Panel-Daten).

Ein Testblock B wird aus zusammenhängenden *Zeitpunkten* gebildet (nicht aus Zeilen),
damit Panel-Daten eines Tages nie auf Train und Test verteilt werden.

Ein Train-Sample *i* bleibt nur erhalten, wenn es vollständig vor oder hinter B liegt:

    vor B:    t1[i] <  min(t0[B])                     (Purge)
    hinter B: t0[i] >  max(t1[B]) + embargo           (Purge + Embargo)

Diese Regel ist bewusst konservativ (strikte Ungleichungen).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import numpy as np

Split = tuple[np.ndarray, np.ndarray]


def _check_times(t0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t0 = np.asarray(t0)
    t1 = np.asarray(t1)
    if t0.shape != t1.shape or t0.ndim != 1:
        raise ValueError("t0 und t1 müssen 1-dimensionale Arrays gleicher Länge sein")
    if len(t0) and np.any(t0[1:] < t0[:-1]):
        raise ValueError("t0 muss aufsteigend sortiert sein")
    if np.any(t1 < t0):
        raise ValueError("t1 muss >= t0 sein")
    return t0, t1


def _time_blocks(t0: np.ndarray, n_blocks: int) -> list[np.ndarray]:
    """Teilt die *eindeutigen* Zeitpunkte in n_blocks zusammenhängende Blöcke."""
    uniq = np.unique(t0)
    if n_blocks > len(uniq):
        raise ValueError(f"n_blocks={n_blocks} > Anzahl Zeitpunkte {len(uniq)}")
    return np.array_split(uniq, n_blocks)


def _rows_in(t0: np.ndarray, times: np.ndarray) -> np.ndarray:
    lo, hi = times[0], times[-1]
    return np.flatnonzero((t0 >= lo) & (t0 <= hi))


def _shift(t, embargo):
    """t + embargo. Bei Datumsachsen muss embargo ein np.timedelta64 sein (0 erlaubt),
    damit eindeutig ist, ob Handels- oder Kalendertage gemeint sind."""
    if isinstance(embargo, np.timedelta64):  # Achtung: timedelta64 ist Unterklasse von integer
        return t + embargo
    if isinstance(embargo, (int, float, np.integer)) and embargo == 0:
        return t
    if np.issubdtype(np.asarray(t).dtype, np.datetime64) and not isinstance(
        embargo, np.timedelta64
    ):
        raise TypeError("Bei Datumsachsen embargo als np.timedelta64 angeben")
    return t + embargo


def purge_train(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    embargo=0,
) -> np.ndarray:
    """Entfernt aus train_idx alle Samples, die einen (zusammenhängenden) Testblock
    über Label-Intervalle oder das Embargo berühren."""
    if len(test_idx) == 0:
        return train_idx
    b_start = t0[test_idx].min()
    b_end = t1[test_idx].max()
    tr0, tr1 = t0[train_idx], t1[train_idx]
    keep = (tr1 < b_start) | (tr0 > _shift(b_end, embargo))
    return train_idx[keep]


@dataclass(frozen=True)
class PurgedKFold:
    """K-Fold über zusammenhängende Zeitblöcke mit Purge und Embargo.

    Train enthält auch Daten *nach* dem Testblock (klassisches Purged K-Fold nach
    López de Prado). Für reine Vorwärtsauswertung WalkForward verwenden.
    ``embargo`` in Einheiten der Zeitachse (z. B. Tage als int oder np.timedelta64).
    """

    n_splits: int = 5
    embargo: object = 0

    def split(self, t0, t1) -> Iterator[Split]:
        t0, t1 = _check_times(t0, t1)
        all_idx = np.arange(len(t0))
        for block in _time_blocks(t0, self.n_splits):
            test = _rows_in(t0, block)
            train = np.setdiff1d(all_idx, test, assume_unique=True)
            yield purge_train(train, test, t0, t1, self.embargo), test


@dataclass(frozen=True)
class WalkForward:
    """Vorwärts-Auswertung: Train liegt immer vollständig vor dem Testblock.

    Die eindeutigen Zeitpunkte werden in ``n_blocks`` Blöcke geteilt; die ersten
    ``min_train_blocks`` dienen nur als Training. ``max_train_blocks`` begrenzt das
    Fenster (rollierend), None = expandierend.
    """

    n_blocks: int = 10
    min_train_blocks: int = 3
    max_train_blocks: int | None = None

    def split(self, t0, t1) -> Iterator[Split]:
        t0, t1 = _check_times(t0, t1)
        if not 1 <= self.min_train_blocks < self.n_blocks:
            raise ValueError("Es muss 1 <= min_train_blocks < n_blocks gelten")
        blocks = _time_blocks(t0, self.n_blocks)
        for k in range(self.min_train_blocks, self.n_blocks):
            first = 0 if self.max_train_blocks is None else max(0, k - self.max_train_blocks)
            train_times = np.concatenate(blocks[first:k])
            train = _rows_in(t0, train_times)
            test = _rows_in(t0, blocks[k])
            # nur Purge nötig: hinter dem Test liegt kein Train
            yield purge_train(train, test, t0, t1, embargo=0), test


@dataclass(frozen=True)
class CombinatorialPurgedCV:
    """CPCV (López de Prado 2018, Kap. 12): N Zeitgruppen, je k als Test.

    Ergibt C(N, k) Splits und phi = k/N * C(N, k) vollständige Backtest-Pfade.
    Purge/Embargo wird für jede Testgruppe einzeln angewandt.
    """

    n_groups: int = 6
    n_test_groups: int = 2
    embargo: object = 0

    @property
    def n_paths(self) -> int:
        from math import comb

        return comb(self.n_groups, self.n_test_groups) * self.n_test_groups // self.n_groups

    def _combos(self) -> list[tuple[int, ...]]:
        return list(combinations(range(self.n_groups), self.n_test_groups))

    def split(self, t0, t1) -> Iterator[Split]:
        t0, t1 = _check_times(t0, t1)
        blocks = _time_blocks(t0, self.n_groups)
        groups = [_rows_in(t0, b) for b in blocks]
        all_idx = np.arange(len(t0))
        for combo in self._combos():
            test = np.concatenate([groups[g] for g in combo])
            train = np.setdiff1d(all_idx, test, assume_unique=True)
            for g in combo:
                train = purge_train(train, groups[g], t0, t1, self.embargo)
            yield train, np.sort(test)

    def path_assignment(self) -> np.ndarray:
        """Matrix [n_paths, n_groups]: welcher Split liefert Gruppe g für Pfad p.

        Jede Gruppe ist in C(N-1, k-1) = n_paths Splits Test; der p-te davon gehört
        zu Pfad p.
        """
        out = np.full((self.n_paths, self.n_groups), -1, dtype=int)
        seen = np.zeros(self.n_groups, dtype=int)
        for s, combo in enumerate(self._combos()):
            for g in combo:
                out[seen[g], g] = s
                seen[g] += 1
        assert (out >= 0).all()
        return out


def label_end_positions(n: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Hilfsfunktion für eine einzelne Zeitreihe in Positionen: t0=i, t1=i+horizon."""
    t0 = np.arange(n)
    return t0, t0 + horizon
