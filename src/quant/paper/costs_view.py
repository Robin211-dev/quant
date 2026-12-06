"""Kostenvorschau vor dem Trade: exakt dieselbe Rechnung wie PaperAccount.buy/sell."""

from __future__ import annotations

import math

from quant.paper.account import EPS, AccountError, PaperAccount, trade_cost_eur
from quant.paper.prices import Quote

WARN_BREAKEVEN_PCT = 0.5


def _var_rate(profile: dict) -> float:
    return (
        float(profile.get("half_spread_bps", 0.0)) + float(profile.get("slippage_bps", 0.0))
    ) / 1e4


def min_order_eur(profile: dict, target_breakeven_pct: float = 0.25) -> float | None:
    """Mindestbetrag, ab dem der Roundtrip-Breakeven <= Ziel bleibt (Näherung auf Bruttobetrag):
    2*fee / (target/100 - 2*var_rate); None, wenn der Nenner <= 0 ist."""
    den = target_breakeven_pct / 100 - 2 * _var_rate(profile)
    if den <= 0:
        return None
    return 2 * float(profile.get("fee_fixed_eur", 0.0)) / den


def trade_preview(
    account_or_profile: PaperAccount | dict,
    symbol: str,
    quote: Quote,
    eur_amount: float | None = None,
    qty: float | None = None,
) -> dict:
    if (eur_amount is None) == (qty is None):
        raise AccountError("Genau eines von eur_amount und qty angeben")
    if isinstance(account_or_profile, PaperAccount):
        profile = account_or_profile.cost_profile(symbol)
        frac = account_or_profile._frac()
    else:
        profile, frac = dict(account_or_profile), True
    p = quote.price_eur
    if eur_amount is not None:
        if not eur_amount > 0:
            raise AccountError("Betrag muss positiv sein")
        cost_buy = trade_cost_eur(profile, eur_amount)
        q = (eur_amount - cost_buy) / p
        if q <= 0:
            raise AccountError("Betrag deckt die Kosten nicht")
        if not frac:
            q = math.floor(q + EPS)
            if q < 1:
                raise AccountError("Betrag reicht nicht für eine ganze Aktie")
            cost_buy = trade_cost_eur(profile, q * p)
    else:
        assert qty is not None
        if not qty > 0:
            raise AccountError("Menge muss positiv sein")
        q = float(qty)
        cost_buy = trade_cost_eur(profile, q * p)
    notional = q * p
    cost_sell = trade_cost_eur(profile, notional)
    roundtrip = cost_buy + cost_sell
    breakeven = roundtrip / notional * 100
    warning = None
    if breakeven > WARN_BREAKEVEN_PCT:
        warning = (
            f"Kosten fressen {breakeven:.2f} % des Einsatzes: der Kurs müsste um "
            f"{breakeven:.2f} % steigen, nur um Kauf und Verkauf zu decken."
        )
    return {
        "qty": q,
        "notional_eur": notional,
        "cost_buy_eur": cost_buy,
        "est_cost_sell_eur": cost_sell,
        "roundtrip_cost_eur": roundtrip,
        "breakeven_pct": breakeven,
        "warning": warning,
        "min_order_eur": min_order_eur(profile),
    }
