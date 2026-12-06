"""Positionsgröße nach Volatilitätsprognose (Risiko-Budget, keine Renditeaussage)."""

from __future__ import annotations

import math

from quant.paper.prices import PriceService


class SizingError(ValueError):
    """Keine verwertbare Volatilitätsprognose."""


def suggest_amount(
    account_value_eur: float,
    cash_eur: float,
    vol_forecast_ann: float,
    target_risk_ann: float = 0.05,
    max_weight: float = 0.5,
) -> dict:
    if not (math.isfinite(vol_forecast_ann) and vol_forecast_ann > 0):
        raise SizingError("Volatilitätsprognose ungültig")
    by_risk = account_value_eur * target_risk_ann / vol_forecast_ann
    by_weight = account_value_eur * max_weight
    amount = max(0.0, min(by_risk, by_weight, cash_eur))
    binding = min(
        (("Risiko-Ziel", by_risk), ("Maximalgewicht", by_weight), ("verfügbares Cash", cash_eur)),
        key=lambda x: x[1],
    )[0]
    contrib = amount / account_value_eur * vol_forecast_ann if account_value_eur > 0 else 0.0
    text = (
        f"Position trägt ≈ {contrib * 100:.1f} % Jahresvolatilität zum Konto bei "
        f"(Prognose {vol_forecast_ann * 100:.1f} % p.a., Ziel {target_risk_ann * 100:.1f} %; "
        f"begrenzt durch: {binding}). Das reduziert Risiko, sagt nichts über Rendite."
    )
    return {
        "amount_eur": amount,
        "weight": amount / account_value_eur if account_value_eur > 0 else 0.0,
        "risk_contribution_ann": contrib,
        "binding": binding,
        "vol_forecast_ann": vol_forecast_ann,
        "reason": text,
    }


def vol_for_symbol(price_service: PriceService, symbol: str) -> float:
    from quant.overview.metrics import gjr_vol_forecast

    ret = price_service.series(symbol, "adj_close").pct_change(fill_method=None).dropna()
    vol, failed = gjr_vol_forecast(ret)
    if not math.isfinite(vol):
        why = "Modell nicht konvergiert" if failed else "zu wenig Daten"
        raise SizingError(f"Keine GJR-Volatilitätsprognose für {symbol} ({why})")
    return vol
