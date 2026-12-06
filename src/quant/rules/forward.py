"""Vorwärtsauswertung eines Bot-Kontos (rein beschreibend)."""

from __future__ import annotations

import math

import numpy as np

from quant.paper.account import PaperAccount
from quant.rules import registry
from quant.rules.bot import account_name
from quant.validation.metrics import sharpe
from quant.validation.power import days_for_sharpe_diff

MIN_DAYS_SHARPE = 20
MIN_DAYS_STATUS = 252


def forward_status(
    name: str,
    version: int | None,
    journal_dir,
    price_service,
    registry_path,
    benchmark: str = "SPY",
) -> dict:
    entry = registry.get(name, version, registry_path)
    version = entry["version"]
    acc = PaperAccount.load(account_name(name, version), journal_dir=journal_dir)
    eq = acc.equity_history(price_service).dropna()
    n = len(eq)
    nan = float("nan")
    out = {
        "name": name,
        "version": version,
        "registered_at": entry["registered_at"],
        "start": eq.index[0] if n else None,
        "end": eq.index[-1] if n else None,
        "n_days": n,
        "return": float(eq.iloc[-1] / eq.iloc[0] - 1) if n > 1 else nan,
        "sharpe": nan,
        "bench_return": nan,
        "bench_sharpe": nan,
        "sharpe_diff": nan,
        "days_needed": None,
    }
    r = eq.pct_change().dropna()
    if len(r) >= MIN_DAYS_SHARPE:
        out["sharpe"] = sharpe(r, 252)
    try:
        b = price_service.eur_series(benchmark)
        b = b.reindex(b.index.union(eq.index)).ffill().reindex(eq.index)
        if b.notna().all() and n > 1:
            out["bench_return"] = float(b.iloc[-1] / b.iloc[0] - 1)
            if len(r) >= MIN_DAYS_SHARPE:
                out["bench_sharpe"] = sharpe(b.pct_change().dropna(), 252)
    except Exception:  # Benchmark fehlt: nur Teilauswertung
        pass
    if math.isfinite(out["sharpe"]) and math.isfinite(out["bench_sharpe"]):
        out["sharpe_diff"] = out["sharpe"] - out["bench_sharpe"]
        if out["sharpe_diff"] != 0:
            ra, rb = r.align(b.pct_change().dropna(), join="inner")
            rho = float(np.corrcoef(ra, rb)[0, 1]) if len(ra) > 2 else 0.0
            out["days_needed"] = days_for_sharpe_diff(
                out["sharpe"], out["bench_sharpe"], max(-1.0, min(1.0, rho))
            )
    out["status"] = "zu kurz (< 252 Handelstage)" if n < MIN_DAYS_STATUS else "läuft"
    return out
