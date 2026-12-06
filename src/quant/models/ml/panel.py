"""Panel-Datensatz und Walk-forward-Vorhersage für die ML-Baseline (M4).

Ziel (Label): Richtung der kumulierten Rendite über die nächsten ``horizon`` Handelstage
des jeweiligen Symbols, y = 1[r(t, t+h] > 0]. Features: quant.features.REGISTRY, je
Symbol kausal berechnet. Samples sind (Datum, Symbol); t0 = Datum, t1 = Datum der
Label-Endzeile desselben Symbols.

Validierung: WalkForward über Kalenderdaten (alle Symbole eines Datums gemeinsam);
Purge entfernt Train-Samples, deren Label in den Testblock reicht. Modelle werden
pro Fold komplett neu gefittet (inkl. Skalierung in Pipelines).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.features import REGISTRY, compute_features
from quant.features.labels import direction, label_end_times
from quant.validation.splitters import WalkForward


@dataclass
class PanelData:
    X: pd.DataFrame  # Features, Index = RangeIndex, sortiert nach (date, symbol)
    y: np.ndarray
    t0: np.ndarray  # datetime64 – Beobachtungszeitpunkt
    t1: np.ndarray  # datetime64 – Label-Ende
    meta: pd.DataFrame  # date, symbol, group, ret_next (Rendite t→t+1 für Backtests)


def build_panel(
    prices: pd.DataFrame,
    horizon: int = 5,
    features: list[str] | None = None,
    groups: dict[str, str] | None = None,
) -> PanelData:
    """prices: Long-Format aus quant.data.load.load_prices (date, symbol, ret, ...)."""
    features = features or list(REGISTRY)
    parts = []
    for sym, df in prices.groupby("symbol", sort=True):
        df = df.sort_values("date").set_index("date")
        feats = compute_features(df, features)
        part = feats.copy()
        part["y"] = direction(df["ret"], horizon)
        part["t1"] = label_end_times(df.index, horizon)
        part["ret_next"] = df["ret"].shift(-1)  # nur für Backtest-Auswertung, nie Feature
        part["symbol"] = sym
        parts.append(part.reset_index(names="date"))
    panel = pd.concat(parts, ignore_index=True)
    panel[features] = panel[features].replace([np.inf, -np.inf], np.nan)
    panel = panel.dropna(subset=[*features, "y", "t1"])
    panel = panel.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    meta = panel[["date", "symbol", "ret_next"]].copy()
    meta["group"] = meta["symbol"].map(lambda s: (groups or {}).get(s, "unknown"))
    return PanelData(
        X=panel[features].reset_index(drop=True),
        y=panel["y"].to_numpy().astype(int),
        t0=panel["date"].to_numpy(),
        t1=pd.to_datetime(panel["t1"]).to_numpy(),
        meta=meta,
    )


def walk_forward_predict(
    data: PanelData,
    model_factory: Callable[[], object],
    splitter: WalkForward | None = None,
) -> pd.DataFrame:
    """Out-of-sample-Wahrscheinlichkeiten P(y=1) für alle Test-Samples.

    Rückgabe: meta-Spalten + y, proba, fold, train_base_rate (Anteil y=1 im Train-Fold –
    die naive Referenz, ebenfalls ohne Zukunftsinformation).
    """
    splitter = splitter or WalkForward(n_blocks=12, min_train_blocks=4)
    out = []
    X = data.X.to_numpy()
    for fold, (train, test) in enumerate(splitter.split(data.t0, data.t1)):
        model = model_factory()
        model.fit(X[train], data.y[train])
        proba = model.predict_proba(X[test])[:, 1]
        chunk = data.meta.iloc[test].copy()
        chunk["y"] = data.y[test]
        chunk["proba"] = proba
        chunk["fold"] = fold
        chunk["train_base_rate"] = data.y[train].mean()
        chunk["train_end"] = data.t0[train].max()
        out.append(chunk)
    return pd.concat(out).reset_index(drop=True)


def auc_ci_effective(
    y: np.ndarray,
    proba: np.ndarray,
    dates: np.ndarray,
    horizon: int,
    n_boot: int = 500,
    seed: int = 0,
    block_days: int | None = None,
    level: float = 0.95,
):
    """AUC mit 95-%-Konfidenzintervall per Moving-Block-Bootstrap über **Handelstage**.

    Alle Symbole eines Datums bleiben zusammen (Querschnittsabhängigkeit), Blöcke aus
    aufeinanderfolgenden Daten fangen überlappende Labels und Volatilitäts-Cluster ein.
    Blocklänge: max(20, 4·h) Tage. Überdeckung unter H0 ist in tests/test_ml_panel.py
    per Simulation geprüft.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    proba = np.asarray(proba)
    auc = roc_auc_score(y, proba)
    days, inv = np.unique(np.asarray(dates), return_inverse=True)
    n_days = len(days)
    block = block_days or max(20, 4 * horizon)
    block = min(block, n_days)
    rows_of_day = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n_days - block + 1, size=n_blocks)
        day_idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_days]
        idx = np.concatenate([rows_of_day[d] for d in day_idx])
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], proba[idx]))
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(boots, [tail, 100 - tail])
    return float(auc), float(lo), float(hi)


def positions_from_proba(pred: pd.DataFrame, threshold: str | float = "base_rate") -> pd.Series:
    """Long/Flat je Sample: long, wenn P(y=1) über der Train-Basisrate (bzw. Schwelle)."""
    thr = pred["train_base_rate"] if threshold == "base_rate" else float(threshold)
    return (pred["proba"] > thr).astype(float)
