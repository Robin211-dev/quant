"""Einmaliger, präregistrierter Hold-out-Test (siehe docs/preregistration-holdout.md).

Läuft GENAU EINMAL: Sobald die Ledger-Familie ``holdout_v1`` Einträge hat, verweigert
``run_holdout`` jede weitere Ausführung. Alle Festlegungen (Symbole, Modelle, Tests,
Schwellen) stammen aus der Präregistrierung und dürfen hier nicht verändert werden.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from quant.backtest.engine import CostModel
from quant.models.ml.models import model_grid
from quant.models.ml.panel import auc_ci_effective, build_panel
from quant.models.vol.evaluate import diebold_mariano, qlike, vol_forecasts
from quant.reporting.common import fmt, git_commit, interpretation, md_table
from quant.reporting.ml import _portfolio, _symbol_nets
from quant.validation.ledger import Ledger
from quant.validation.metrics import sharpe_difference_test, summarize

FAMILY = "holdout_v1"
H1_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "EXS1.DE", "EUNL.DE", "SXR8.DE"]
H2_MODEL = "lgbm_large"
HORIZON = 5
ALPHA = 0.05


LOCK_FILE = Path("experiments/holdout_v1.lock")  # im Git; zweite, unabhängige Sperre


class HoldoutAlreadyUsed(RuntimeError):
    pass


def _rets(prices: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        str(sym): sub.sort_values("date").set_index("date")["ret"].astype(float)
        for sym, sub in prices.groupby("symbol")
    }


def evaluate_h1(prices: pd.DataFrame, holdout_start: pd.Timestamp, n_jobs: int = 1) -> dict:
    from joblib import Parallel, delayed

    rets = _rets(prices)
    missing = [s for s in H1_SYMBOLS if s not in rets]
    if missing:
        raise ValueError(f"Präregistrierte Symbole fehlen in den Daten: {missing}")
    syms = list(H1_SYMBOLS)
    fcs = Parallel(n_jobs=n_jobs)(delayed(vol_forecasts)(rets[s].dropna()) for s in syms)
    diffs, per_symbol = {}, []
    for sym, fc in zip(syms, fcs, strict=True):
        fc = fc[fc.index >= holdout_start]
        d = qlike(fc["realized"], fc["gjr"]) - qlike(fc["realized"], fc["ewma"])
        diffs[sym] = d
        stat, p2 = diebold_mariano(d, pd.Series(0.0, index=d.index))
        per_symbol.append(
            {"symbol": sym, "n": len(d), "mean_diff": float(d.mean()), "dm": stat, "p_two": p2}
        )
    pooled = pd.concat(diffs, axis=1).mean(axis=1, skipna=True).sort_index()
    stat, _ = diebold_mariano(pooled, pd.Series(0.0, index=pooled.index))
    p_one = float(stats.norm.cdf(stat))  # H1: E[d] < 0
    return {
        "n_days": len(pooled),
        "first": pooled.index.min(),
        "last": pooled.index.max(),
        "mean_diff": float(pooled.mean()),
        "dm_stat": stat,
        "p_one_sided": p_one,
        "reject_h0": bool(p_one < ALPHA),
        "per_symbol": pd.DataFrame(per_symbol),
    }


def split_holdout(data, holdout_start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Train: Label-Ende vor dem Hold-out (Purge). Test: Beobachtung im Hold-out."""
    hs = np.datetime64(holdout_start)
    train = np.flatnonzero(data.t1 < hs)
    test = np.flatnonzero(data.t0 >= hs)
    return train, test


def evaluate_h2(prices, universe, holdout_start: pd.Timestamp, n_jobs: int = 4) -> dict:
    groups = {u["symbol"]: u["group"] for u in universe}
    data = build_panel(prices, HORIZON, groups=groups)
    train, test = split_holdout(data, holdout_start)
    factory, params = model_grid(n_jobs)[H2_MODEL]
    model = factory()
    X = data.X.to_numpy()
    model.fit(X[train], data.y[train])
    proba = model.predict_proba(X[test])[:, 1]
    y = data.y[test]
    auc, lo90, hi90 = auc_ci_effective(y, proba, data.t0[test], HORIZON, level=0.90)
    pred = data.meta.iloc[test].copy()
    pred["y"], pred["proba"] = y, proba
    pred["train_base_rate"] = data.y[train].mean()

    rets = _rets(prices)
    costs = {u["symbol"]: CostModel.from_config(u["cost_profile"]) for u in universe}
    model_nets, bh_nets, turnover = _symbol_nets(pred, rets, costs, 1.0)
    etfs = [u["symbol"] for u in universe if u["group"] in ("us_etf", "xetra_etf")]
    strat, bh = _portfolio(model_nets, etfs), _portfolio(bh_nets, etfs)
    common = strat.index.intersection(bh.index)
    sd = sharpe_difference_test(strat.loc[common].to_numpy(), bh.loc[common].to_numpy())
    return {
        "n_train": len(train),
        "n_test": len(test),
        "train_last_t1": pd.Timestamp(data.t1[train].max()),
        "test_first_t0": pd.Timestamp(data.t0[test].min()),
        "auc": auc,
        "auc_lo90": lo90,
        "auc_hi90": hi90,
        "reject_h0": bool(lo90 > 0.5),
        "base_rate_train": float(data.y[train].mean()),
        "base_rate_test": float(y.mean()),
        "strategy": summarize(strat.to_numpy()),
        "buy_and_hold": summarize(bh.to_numpy()),
        "sharpe_diff": sd,
        "turnover": float(np.mean([turnover[s] for s in etfs if s in turnover])),
        "params": params,
    }


def run_holdout(
    prices_full: pd.DataFrame,
    universe: list[dict],
    ledger: Ledger,
    holdout_start: str,
    snapshot_id: str,
    out_path,
    n_jobs: int = 4,
    interpretation_path="docs/interpretations/holdout.md",
    lock_file: Path | None = None,
) -> dict:
    lock = Path(lock_file) if lock_file is not None else LOCK_FILE
    if lock.exists() or any(r["family"] == FAMILY for r in ledger.records()):
        raise HoldoutAlreadyUsed(
            "Der Hold-out wurde bereits ausgewertet (Ledger-Familie holdout_v1). Ein erneuter "
            "Test ist laut Präregistrierung nicht zulässig."
        )
    hs = pd.Timestamp(holdout_start)
    # Sperre VOR jeder Auswertung setzen: Auch ein Abbruch zählt als verbrauchter Hold-out.
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        f"holdout_v1 gestartet {datetime.now(UTC).isoformat(timespec='seconds')} "
        f"snapshot={snapshot_id} holdout_start={holdout_start}\n"
    )
    h1 = evaluate_h1(prices_full, hs, n_jobs)
    h2 = evaluate_h2(prices_full, universe, hs, n_jobs)
    ledger.log(
        FAMILY,
        "H1_gjr_vs_ewma_equity_etfs",
        {"version": 1, "symbols": H1_SYMBOLS, "test": "DM one-sided pooled", "alpha": ALPHA},
        {
            "sr_period": None,
            "n_obs": h1["n_days"],
            "dm_stat": h1["dm_stat"],
            "p_one_sided": h1["p_one_sided"],
            "mean_diff": h1["mean_diff"],
        },
        snapshot_id,
    )
    ledger.log(
        FAMILY,
        "H2_lgbm_large_direction",
        {"version": 1, "model": H2_MODEL, "horizon": HORIZON, **h2["params"]},
        {
            "sr_period": h2["strategy"]["sr_period"],
            "n_obs": h2["strategy"]["n_obs"],
            "auc": h2["auc"],
            "auc_lo90": h2["auc_lo90"],
        },
        snapshot_id,
    )
    md = _render(h1, h2, holdout_start, snapshot_id, interpretation_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(md, encoding="utf-8")
    return {"h1": h1, "h2": h2}


def _render(h1, h2, holdout_start, snapshot_id, interpretation_path) -> str:
    L = [
        "# Hold-out-Test (einmalig, präregistriert)",
        "",
        f"- Snapshot-ID: `{snapshot_id}`",
        f"- Git-Commit: `{git_commit()}`",
        f"- Erstellt: {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC",
        f"- Hold-out ab {holdout_start}; Festlegungen: `docs/preregistration-holdout.md`",
        "- Keine Anlageberatung.",
        "",
        "## H1 – GJR-GARCH vs. EWMA (Aktien-ETFs, 1-Tages-Varianz, QLIKE)",
        "",
        f"Zeitraum {h1['first']:%Y-%m-%d} bis {h1['last']:%Y-%m-%d}, {h1['n_days']} Tage. "
        f"Mittlere Verlustdifferenz (GJR − EWMA): {h1['mean_diff']:+.4f} (negativ = GJR besser). "
        f"DM-Statistik {h1['dm_stat']:.2f}, einseitiger p-Wert {h1['p_one_sided']:.4f}. "
        f"**H0 {'verworfen' if h1['reject_h0'] else 'nicht verworfen'}** (α = {ALPHA}).",
        "",
    ]
    rows = [
        [r["symbol"], str(r["n"]), f"{r['mean_diff']:+.4f}", fmt(r["dm"]), fmt(r["p_two"], 3)]
        for _, r in h1["per_symbol"].iterrows()
    ]
    L += ["Je Symbol (nur deskriptiv):", ""]
    L += md_table(["Symbol", "N", "Δ QLIKE", "DM", "p (zweiseitig)"], rows)
    s, b, sd = h2["strategy"], h2["buy_and_hold"], h2["sharpe_diff"]
    L += [
        f"## H2 – {H2_MODEL}: Richtung über {HORIZON} Tage",
        "",
        f"Training: {h2['n_train']} Samples mit Label-Ende ≤ {h2['train_last_t1']:%Y-%m-%d}; "
        f"Test: {h2['n_test']} Samples ab {h2['test_first_t0']:%Y-%m-%d}. "
        f"Basisrate Train {h2['base_rate_train']:.3f}, Hold-out {h2['base_rate_test']:.3f}.",
        "",
        f"AUC {h2['auc']:.3f}, 90-%-KI [{h2['auc_lo90']:.3f}; {h2['auc_hi90']:.3f}] → "
        f"**H0 (AUC ≤ 0,5) {'verworfen' if h2['reject_h0'] else 'nicht verworfen'}**.",
        "",
        "Deskriptiv – Long/Flat im ETF-Portfolio, netto nach Kosten:",
        "",
    ]
    L += md_table(
        ["Strategie", "Sharpe p.a.", "Ann. Rendite", "MDD", "Turnover p.a."],
        [
            [
                H2_MODEL,
                fmt(s["sharpe_ann"]),
                fmt(s["ann_return"], 1, True),
                fmt(s["max_drawdown"], 1, True),
                fmt(h2["turnover"]),
            ],
            [
                "buy_and_hold",
                fmt(b["sharpe_ann"]),
                fmt(b["ann_return"], 1, True),
                fmt(b["max_drawdown"], 1, True),
                "-",
            ],
        ],
    )
    L += [
        f"Sharpe-Differenz-Test (Modell − B&H): z = {fmt(sd['z'])}, p = {fmt(sd['p'], 3)} "
        f"(SR p.a. {fmt(sd['sr_a'] * np.sqrt(252))} vs. {fmt(sd['sr_b'] * np.sqrt(252))}).",
        "",
        "## Einordnung",
        "",
        interpretation(interpretation_path, snapshot_id),
        "",
    ]
    return "\n".join(L)


__all__ = ["HoldoutAlreadyUsed", "evaluate_h1", "evaluate_h2", "run_holdout", "split_holdout"]
