"""Labels (bewusst zukunftsgerichtet – NIE als Feature verwenden, nicht in REGISTRY).

Label zum Zeitpunkt t nutzt Renditen in (t, t+h]. Für die Splitter gilt t0 = t,
t1 = Zeitpunkt t+h (siehe quant.validation.splitters).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_return(ret: pd.Series, horizon: int) -> pd.Series:
    """Kumulierte einfache Rendite von Schluss t bis Schluss t+horizon."""
    lr = np.log1p(ret)
    fwd = lr.rolling(horizon).sum().shift(-horizon)
    return np.expm1(fwd)


def label_end_times(index: pd.Index, horizon: int) -> pd.Series:
    """t1 je Zeile: Index-Wert horizon Zeilen später (NaT am Ende)."""
    vals = pd.Series(index, index=index)
    return vals.shift(-horizon)


def direction(ret: pd.Series, horizon: int) -> pd.Series:
    """1 wenn Vorwärtsrendite > 0, 0 sonst; NaN wo nicht definiert."""
    fr = forward_return(ret, horizon)
    return (fr > 0).astype(float).where(fr.notna())
