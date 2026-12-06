"""Modellraster für M4. Bewusst klein: jede Konfiguration ist ein Versuch (Ledger-Familie
``ml_direction_v1``) und erhöht die DSR-Hürde. Regularisierung ist stark gewählt, weil das
Signal-Rausch-Verhältnis bei Renditen sehr gering ist.

Skalierung (nur Logit) steckt in der Pipeline und wird pro Fold nur auf Train gefittet.
"""

from __future__ import annotations

from collections.abc import Callable

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VERSION = 1


def _lgbm(num_leaves: int, min_child_samples: int, n_estimators: int, n_jobs: int):
    return LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=0,
        n_jobs=n_jobs,
        verbose=-1,
    )


def model_grid(n_jobs: int = 4) -> dict[str, tuple[Callable[[], object], dict]]:
    """name → (factory, params für das Ledger)."""
    return {
        "logreg": (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
            {"model": "logreg", "C": 0.1},
        ),
        "lgbm_small": (
            lambda: _lgbm(7, 500, 200, n_jobs),
            {"model": "lgbm", "num_leaves": 7, "min_child_samples": 500, "n_estimators": 200},
        ),
        "lgbm_medium": (
            lambda: _lgbm(15, 300, 300, n_jobs),
            {"model": "lgbm", "num_leaves": 15, "min_child_samples": 300, "n_estimators": 300},
        ),
        "lgbm_large": (
            lambda: _lgbm(31, 100, 400, n_jobs),
            {"model": "lgbm", "num_leaves": 31, "min_child_samples": 100, "n_estimators": 400},
        ),
    }
