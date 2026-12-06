"""Paper-Konto per Event-Sourcing: append-only Journal (JSONL), Zustand nur durch Replay.

Kein Echtgeld, keine Broker-Anbindung. Kosten je Trade-Seite:
    cost_eur = notional_eur * (half_spread_bps + slippage_bps) / 1e4 + fee_fixed_eur
Verkäufe verbrauchen Lots nach FIFO. Kein Leerverkauf, kein Kauf ohne ausreichend Cash.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quant.paper.prices import PriceService, Quote

EPS = 1e-9
TRADE_COLUMNS = [
    "entry_ts",
    "exit_ts",
    "symbol",
    "qty",
    "entry_price_eur",
    "exit_price_eur",
    "costs_eur",
    "pnl_eur",
    "return_pct",
    "holding_seconds",
    "is_daytrade",
    "reason_entry",
    "reason_exit",
    "source_entry",
    "source_exit",
    "rule_entry",
    "rule_exit",
]


class AccountError(ValueError):
    """Ungültige Konto-Operation (Cash, Leerverkauf, unbekannter Titel ...)."""


def default_journal_dir() -> Path:
    from quant.config import load_settings, project_root

    return project_root() / load_settings()["paper"]["journal_dir"]


def cost_profile_for(
    symbol: str, universe: list[dict] | None = None, costs: dict | None = None
) -> dict:
    from quant.config import load_costs, load_universe

    universe = universe if universe is not None else load_universe()
    costs = costs if costs is not None else load_costs()
    for u in universe:
        if u["symbol"] == symbol:
            return dict(costs["profiles"][u["cost_profile"]])
    raise AccountError(f"Unbekanntes Symbol (nicht im Universum): {symbol}")


def trade_cost_eur(profile: dict, notional_eur: float) -> float:
    bps = float(profile.get("half_spread_bps", 0.0)) + float(profile.get("slippage_bps", 0.0))
    return notional_eur * bps / 1e4 + float(profile.get("fee_fixed_eur", 0.0))


def _now() -> datetime:
    return datetime.now(UTC)


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


class PaperAccount:
    def __init__(
        self,
        name: str,
        journal_dir: Path | None = None,
        universe: list[dict] | None = None,
        costs: dict | None = None,
        fractional: bool | None = None,
        broker_profiles: dict | None = None,
    ) -> None:
        if not name or any(c in name for c in "/\\.") or name != name.strip():
            raise AccountError(f"Ungültiger Kontoname: {name!r}")
        self.name = name
        self.journal_dir = Path(journal_dir) if journal_dir is not None else default_journal_dir()
        self._universe = universe
        self._costs = costs
        self._fractional = fractional
        self._broker_profiles = broker_profiles
        self.events: list[dict] = []
        self._reset()

    # -- Pfade / Konstruktion --------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.journal_dir / f"{self.name}.jsonl"

    @classmethod
    def create(
        cls,
        name: str,
        cash: float | None = None,
        ts: datetime | None = None,
        broker_profile: str = "standard",
        **kw,
    ) -> PaperAccount:
        acc = cls(name, **kw)
        acc._broker_fee(broker_profile)  # validiert den Profilnamen
        if acc.path.exists():
            raise AccountError(f"Konto existiert bereits: {name}")
        if cash is None:
            from quant.config import load_settings

            cash = float(load_settings()["paper"]["start_cash_eur"])
        if not cash > 0:
            raise AccountError("Startkapital muss positiv sein")
        acc._append(
            {
                "type": "open",
                "name": name,
                "start_cash_eur": float(cash),
                "broker_profile": broker_profile,
                "ts": (ts or _now()),
            }
        )
        return acc

    @classmethod
    def load(cls, name: str, **kw) -> PaperAccount:
        acc = cls(name, **kw)
        if not acc.path.exists():
            raise AccountError(f"Konto nicht gefunden: {name}")
        with acc.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    acc._apply(json.loads(line))
        if not acc.events or acc.events[0]["type"] != "open":
            raise AccountError(f"Journal ohne open-Ereignis: {acc.path}")
        return acc

    @staticmethod
    def list_accounts(journal_dir: Path | None = None) -> list[str]:
        d = Path(journal_dir) if journal_dir is not None else default_journal_dir()
        return sorted(p.stem for p in d.glob("*.jsonl")) if d.is_dir() else []

    # -- Replay ------------------------------------------------------------------------
    def _reset(self) -> None:
        self.events = []
        self.start_cash = 0.0
        self.cash = 0.0
        self.lots: dict[str, deque[dict]] = {}
        self.closed: list[dict] = []
        self.costs_total = 0.0
        self.broker_profile = "standard"

    def _broker_fee(self, profile_name: str) -> float | None:
        """fee_fixed_eur-Override des Broker-Profils (None = Gebühr laut costs.yaml)."""
        profiles = self._broker_profiles
        if profiles is None:
            from quant.config import load_settings

            profiles = load_settings()["paper"].get("broker_profiles") or {}
        if profile_name == "standard" and "standard" not in profiles:
            return None
        if profile_name not in profiles:
            raise AccountError(f"Unbekanntes Broker-Profil: {profile_name}")
        fee = profiles[profile_name].get("fee_fixed_eur")
        return None if fee is None else float(fee)

    @property
    def opened_at(self) -> datetime:
        return _parse(self.events[0]["ts"])

    def _apply(self, ev: dict) -> None:
        t = ev["type"]
        if t == "open":
            if self.events:
                raise AccountError("Mehrfaches open-Ereignis")
            self.start_cash = self.cash = float(ev["start_cash_eur"])
            self.broker_profile = ev.get("broker_profile", "standard")
        elif t == "buy":
            self.cash -= ev["qty"] * ev["price_eur"] + ev["cost_eur"]
            self.costs_total += ev["cost_eur"]
            self.lots.setdefault(ev["symbol"], deque()).append(
                {
                    "ts": ev["ts"],
                    "qty": ev["qty"],
                    "qty0": ev["qty"],
                    "price_eur": ev["price_eur"],
                    "cost_eur": ev["cost_eur"],
                    "reason": ev.get("reason", ""),
                    "source": ev.get("source", ""),
                    "rule": ev.get("rule"),
                }
            )
        elif t == "sell":
            self._apply_sell(ev)
        elif t != "note":
            raise AccountError(f"Unbekannter Ereignistyp: {t}")
        self.events.append(ev)

    def _fifo(self, symbol: str, qty: float) -> list[tuple[dict, float]]:
        """Verbrauch (Lot, Menge) nach FIFO, ohne Zustand zu ändern."""
        out, need = [], qty
        for lot in self.lots.get(symbol, ()):
            if need <= EPS:
                break
            take = min(lot["qty"], need)
            out.append((lot, take))
            need -= take
        return out

    def _apply_sell(self, ev: dict) -> None:
        sym, qty = ev["symbol"], ev["qty"]
        held = sum(lot["qty"] for lot in self.lots.get(sym, ()))
        if qty > held + EPS:
            raise AccountError(f"Leerverkauf nicht erlaubt: {sym} verkauft {qty}, gehalten {held}")
        self.cash += qty * ev["price_eur"] - ev["cost_eur"]
        self.costs_total += ev["cost_eur"]
        exit_ts = _parse(ev["ts"])
        for lot, take in self._fifo(sym, qty):
            entry_cost = lot["cost_eur"] * take / lot["qty0"]
            exit_cost = ev["cost_eur"] * take / qty
            costs = entry_cost + exit_cost
            pnl = take * (ev["price_eur"] - lot["price_eur"]) - costs
            basis = take * lot["price_eur"]
            entry_ts = _parse(lot["ts"])
            hold = (exit_ts - entry_ts).total_seconds()
            self.closed.append(
                {
                    "entry_ts": entry_ts,
                    "exit_ts": exit_ts,
                    "symbol": sym,
                    "qty": take,
                    "entry_price_eur": lot["price_eur"],
                    "exit_price_eur": ev["price_eur"],
                    "costs_eur": costs,
                    "pnl_eur": pnl,
                    "return_pct": pnl / basis * 100 if basis else float("nan"),
                    "holding_seconds": hold,
                    "is_daytrade": entry_ts.date() == exit_ts.date(),  # gleicher Kalendertag (UTC)
                    "reason_entry": lot["reason"],
                    "reason_exit": ev.get("reason", ""),
                    "source_entry": lot["source"],
                    "source_exit": ev.get("source", ""),
                    "rule_entry": lot.get("rule"),
                    "rule_exit": ev.get("rule"),
                }
            )
            lot["qty"] -= take
        self.lots[sym] = deque(lot for lot in self.lots[sym] if lot["qty"] > EPS)
        if not self.lots[sym]:
            del self.lots[sym]

    def _append(self, ev: dict) -> dict:
        ev = dict(ev)
        if isinstance(ev["ts"], datetime):
            ev["ts"] = ev["ts"].astimezone(UTC).isoformat()
        for k in ("quote_time",):
            if isinstance(ev.get(k), datetime):
                ev[k] = ev[k].astimezone(UTC).isoformat()
        self._apply(ev)  # wirft vor dem Schreiben bei ungültigem Ereignis
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return ev

    # -- Handel ------------------------------------------------------------------------
    def _profile(self, symbol: str) -> dict:
        prof = cost_profile_for(symbol, self._universe, self._costs)
        fee = self._broker_fee(self.broker_profile)
        if fee is not None:
            prof["fee_fixed_eur"] = fee
        return prof

    def cost_profile(self, symbol: str) -> dict:
        """Wirksames Kostenprofil (inkl. Broker-Profil) für Vorschau und Buchung."""
        return self._profile(symbol)

    def _frac(self) -> bool:
        if self._fractional is None:
            from quant.config import load_settings

            self._fractional = bool(load_settings()["paper"]["fractional_shares"])
        return self._fractional

    def positions(self) -> dict[str, float]:
        return {s: sum(lot["qty"] for lot in lots) for s, lots in self.lots.items()}

    def buy(
        self,
        symbol: str,
        eur_amount: float | None = None,
        qty: float | None = None,
        reason: str = "",
        quote: Quote | None = None,
        ts: datetime | None = None,
        rule: str | None = None,
    ) -> dict:
        if quote is None or quote.symbol != symbol:
            raise AccountError("Quote für das Symbol erforderlich")
        if (eur_amount is None) == (qty is None):
            raise AccountError("Genau eines von eur_amount und qty angeben")
        profile = self._profile(symbol)
        p = quote.price_eur
        if eur_amount is not None:
            if not eur_amount > 0:
                raise AccountError("Betrag muss positiv sein")
            cost = trade_cost_eur(profile, eur_amount)
            q = (eur_amount - cost) / p
            if q <= 0:
                raise AccountError("Betrag deckt die Kosten nicht")
            if not self._frac():
                q = math.floor(q + EPS)
                if q < 1:
                    raise AccountError("Betrag reicht nicht für eine ganze Aktie")
                cost = trade_cost_eur(profile, q * p)
        else:
            assert qty is not None
            if not qty > 0:
                raise AccountError("Menge muss positiv sein")
            if not self._frac() and abs(qty - round(qty)) > EPS:
                raise AccountError("Bruchstücke sind deaktiviert (fractional_shares: false)")
            q = float(qty)
            cost = trade_cost_eur(profile, q * p)
        need = q * p + cost
        if need > self.cash + EPS:
            raise AccountError(
                f"Nicht genug Cash: benötigt {need:.2f} EUR, vorhanden {self.cash:.2f}"
            )
        return self._append(
            {
                "type": "buy",
                "symbol": symbol,
                "qty": q,
                "price_local": quote.price_local,
                "price_eur": p,
                "fx": quote.fx_eurusd,
                "cost_eur": cost,
                "reason": reason,
                "rule": rule,
                "source": quote.source,
                "quote_time": quote.quote_time,
                "ts": ts or _now(),
            }
        )

    def sell(
        self,
        symbol: str,
        qty: float | str | None = None,
        reason: str = "",
        quote: Quote | None = None,
        ts: datetime | None = None,
        rule: str | None = None,
    ) -> dict:
        if quote is None or quote.symbol != symbol:
            raise AccountError("Quote für das Symbol erforderlich")
        held = self.positions().get(symbol, 0.0)
        if qty is None or qty == "all":
            q = held
        else:
            q = float(qty)
        if not q > 0 or held <= EPS:
            raise AccountError(f"Keine Position in {symbol} zum Verkaufen")
        if q > held + EPS:
            raise AccountError(f"Leerverkauf nicht erlaubt: {symbol} verkauft {q}, gehalten {held}")
        q = min(q, held)
        cost = trade_cost_eur(self._profile(symbol), q * quote.price_eur)
        if self.cash + q * quote.price_eur - cost < -EPS:
            raise AccountError(
                f"Verkaufserlös {q * quote.price_eur:.2f} EUR deckt die Kosten "
                f"{cost:.2f} EUR nicht (Cash würde negativ)"
            )
        lots = [
            {"ts": lot["ts"], "qty": take, "entry_price_eur": lot["price_eur"]}
            for lot, take in self._fifo(symbol, q)
        ]
        return self._append(
            {
                "type": "sell",
                "symbol": symbol,
                "qty": q,
                "price_local": quote.price_local,
                "price_eur": quote.price_eur,
                "fx": quote.fx_eurusd,
                "cost_eur": cost,
                "lots": lots,
                "reason": reason,
                "rule": rule,
                "source": quote.source,
                "quote_time": quote.quote_time,
                "ts": ts or _now(),
            }
        )

    def note(self, text: str, ts: datetime | None = None) -> dict:
        return self._append({"type": "note", "text": text, "ts": ts or _now()})

    # -- Auswertung --------------------------------------------------------------------
    def trades(self) -> pd.DataFrame:
        return pd.DataFrame(self.closed, columns=TRADE_COLUMNS)

    def valuation(self, price_service: PriceService, live: bool = False) -> dict:
        rows = []
        for sym, lots in sorted(self.lots.items()):
            q = sum(lot["qty"] for lot in lots)
            basis = sum(
                lot["qty"] * lot["price_eur"] + lot["cost_eur"] * lot["qty"] / lot["qty0"]
                for lot in lots
            )
            quote = price_service.live_quote(sym) if live else price_service.last_close(sym)
            mv = q * quote.price_eur
            rows.append(
                {
                    "symbol": sym,
                    "qty": q,
                    "avg_entry_eur": sum(lot["qty"] * lot["price_eur"] for lot in lots) / q,
                    "price_eur": quote.price_eur,
                    "market_value_eur": mv,
                    "unrealized_pnl_eur": mv - basis,
                    "source": quote.source,
                    "quote_time": quote.quote_time,
                }
            )
        total = self.cash + sum(r["market_value_eur"] for r in rows)
        return {
            "name": self.name,
            "start_cash_eur": self.start_cash,
            "cash_eur": self.cash,
            "positions": rows,
            "total_value_eur": total,
            "return_pct": (total / self.start_cash - 1) * 100,
            "realized_pnl_eur": sum(t["pnl_eur"] for t in self.closed),
            "unrealized_pnl_eur": sum(r["unrealized_pnl_eur"] for r in rows),
            "costs_total_eur": self.costs_total,
        }

    def equity_history(self, price_service: PriceService) -> pd.Series:
        """Kontowert (EUR) je Tag ab Eröffnung bis zum letzten Preisdatum (Schlusskurse)."""
        start = pd.Timestamp(self.opened_at.date())
        end = max(price_service.last_date(), start)
        days = pd.bdate_range(start, end)
        if len(days) == 0 or days[0] != start:
            days = days.union(pd.DatetimeIndex([start]))
        evs = [e for e in self.events if e["type"] in ("buy", "sell")]
        symbols = sorted({e["symbol"] for e in evs})
        px = {}
        for s in symbols:
            ser = price_service.eur_series(s)
            px[s] = ser.reindex(ser.index.union(days)).ffill().reindex(days)
        cash = self.start_cash
        qty: dict[str, float] = {s: 0.0 for s in symbols}
        i = 0
        out = []
        for d in days:
            while i < len(evs) and pd.Timestamp(_parse(evs[i]["ts"]).date()) <= d:
                e = evs[i]
                sign = 1 if e["type"] == "buy" else -1
                cash += -sign * e["qty"] * e["price_eur"] - e["cost_eur"]
                qty[e["symbol"]] += sign * e["qty"]
                i += 1
            val = cash
            for s in symbols:
                if abs(qty[s]) > EPS:
                    val += qty[s] * px[s].at[d]
            out.append(val)
        return pd.Series(out, index=days, name="equity_eur")
