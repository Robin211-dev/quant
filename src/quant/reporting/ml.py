"""M4-ML-Bericht: Richtungsklassifikation (Walk-forward) und daraus abgeleitete Strategie."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from quant.backtest.engine import CostModel, run_backtest
from quant.config import load_settings, load_universe
from quant.data.load import load_prices
from quant.features import REGISTRY
from quant.models.ml.models import model_grid
from quant.models.ml.panel import (
    auc_ci_effective,
    build_panel,
    positions_from_proba,
    walk_forward_predict,
)
from quant.reporting.common import fmt, git_commit, interpretation, md_table
from quant.reporting.common import snapshot_id as _snapshot_id
from quant.validation.ledger import Ledger
from quant.validation.metrics import (
    deflated_sharpe_ratio,
    holm_reject,
    probability_of_backtest_overfitting,
    sharpe_difference_test,
    summarize,
)

FAM_ML = "ml_direction_v1"
FAM_RULES = "trend_rules_v1"
BH = "buy_and_hold"
INTERPRETATION = Path("docs/interpretations/ml.md")
COST_MULTS = (1.0, 2.0, 4.0)
SPLITTER_DESC = "WalkForward(12,4)"
PORTFOLIOS = {
    "etf_ew": ("us_etf", "xetra_etf"),
    "largecap_ew": ("us_largecap",),
}
PORTFOLIO_LABEL = {
    "etf_ew": "Alle ETFs (gleichgewichtet)",
    "largecap_ew": "US-Large-Caps (gleichgewichtet, Survivorship-Bias!)",
}


def _splitter():
    from quant.validation.splitters import WalkForward

    return WalkForward(n_blocks=12, min_train_blocks=4)


# ---------------------------------------------------------------- Klassifikation


def _cls_metrics(df: pd.DataFrame, horizon: int, ci: bool) -> dict:
    y = df["y"].to_numpy()
    p = df["proba"].to_numpy()
    base = df["train_base_rate"].to_numpy()
    out = {
        "n": len(df),
        "auc": float("nan"),
        "auc_lo": float("nan"),
        "auc_hi": float("nan"),
        "acc": float("nan"),
        "acc_naive": float("nan"),
        "logloss": float("nan"),
        "logloss_naive": float("nan"),
        "brier": float("nan"),
        "brier_naive": float("nan"),
    }
    if len(df) == 0:
        return out
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    bc = np.clip(base, 1e-6, 1 - 1e-6)
    out["acc"] = float(accuracy_score(y, (p > 0.5).astype(int)))
    out["acc_naive"] = float(accuracy_score(y, (base > 0.5).astype(int)))
    out["logloss"] = float(log_loss(y, pc, labels=[0, 1]))
    out["logloss_naive"] = float(log_loss(y, bc, labels=[0, 1]))
    out["brier"] = float(brier_score_loss(y, pc))
    out["brier_naive"] = float(brier_score_loss(y, bc))
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        if ci:
            try:
                _, lo, hi = auc_ci_effective(y, p, df["date"].to_numpy(), horizon)
                out["auc_lo"], out["auc_hi"] = lo, hi
            except (ValueError, IndexError):
                pass
    return out


def _classification_tables(preds: dict[str, pd.DataFrame], horizon: int):
    tot, grp, fold = [], [], []
    for model, pred in preds.items():
        tot.append({"model": model, **_cls_metrics(pred, horizon, True)})
        for g, sub in pred.groupby("group", sort=True):
            grp.append({"model": model, "group": g, **_cls_metrics(sub, horizon, True)})
        for f, sub in pred.groupby("fold", sort=True):
            fold.append(
                {
                    "model": model,
                    "fold": int(f),
                    "start": sub["date"].min(),
                    "end": sub["date"].max(),
                    **_cls_metrics(sub, horizon, False),
                }
            )
    return pd.DataFrame(tot), pd.DataFrame(grp), pd.DataFrame(fold)


# ---------------------------------------------------------------- Strategie


def _symbol_nets(pred: pd.DataFrame, rets: dict[str, pd.Series], costs: dict, mult: float):
    """Je Symbol Netto-Rendite von Modellstrategie und B&H auf denselben OOS-Tagen."""
    model_nets, bh_nets, turnover = {}, {}, {}
    for sym, sub in pred.groupby("symbol", sort=True):
        sub = sub.sort_values("date")
        pred_idx = pd.DatetimeIndex(sub["date"])
        # Alle Handelstage im OOS-Bereich (auch Tage ohne Vorhersage, z. B. fehlende
        # Features). Dort wird die zuletzt beschlossene Position gehalten (kausal: ffill).
        full = rets[sym].loc[pred_idx.min() : pred_idx.max()]
        idx = full.index
        target = (
            pd.Series(positions_from_proba(sub).to_numpy(), index=pred_idx)
            .reindex(idx)
            .ffill()
            .fillna(0.0)
        )
        ret = full.fillna(0.0)
        cm = costs[sym].scaled(mult)
        res = run_backtest(target, ret, cm)
        model_nets[sym] = res.net
        turnover[sym] = res.annual_turnover
        bh_nets[sym] = run_backtest(pd.Series(1.0, index=idx), ret, cm).net
    return model_nets, bh_nets, turnover


def _portfolio(nets: dict[str, pd.Series], symbols: list[str]) -> pd.Series | None:
    cols = [nets[s] for s in symbols if s in nets]
    if not cols:
        return None
    return pd.concat(cols, axis=1).mean(axis=1).sort_index()


# ---------------------------------------------------------------- Wichtigkeit


def permutation_importance_by_fold(data, factory, splitter=None, n_repeats=3, seed=0):
    """Je Fold (gleiche Splits wie walk_forward_predict) Permutation-Importance auf den
    Testdaten (Score: AUC) und – falls vorhanden – LightGBM-Gain. Rückgabe: (long-DataFrame
    fold/feature/perm/gain, Liste der Test-Indizes je Fold)."""
    splitter = splitter or _splitter()
    X = data.X.to_numpy()
    names = list(data.X.columns)
    rows, tests = [], []
    for fold, (train, test) in enumerate(splitter.split(data.t0, data.t1)):
        tests.append(test)
        model = factory()
        model.fit(X[train], data.y[train])
        gain = None
        if hasattr(model, "booster_"):
            g = np.asarray(model.booster_.feature_importance(importance_type="gain"), float)
            gain = g / g.sum() if g.sum() > 0 else g
        if len(np.unique(data.y[test])) < 2:
            continue
        pi = permutation_importance(
            model,
            X[test],
            data.y[test],
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=seed,
        )
        for j, name in enumerate(names):
            rows.append(
                {
                    "fold": fold,
                    "feature": name,
                    "perm": float(pi.importances_mean[j]),
                    "gain": float(gain[j]) if gain is not None else np.nan,
                }
            )
    return pd.DataFrame(rows), tests


def _importance_summary(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby("feature", sort=False)
    out = pd.DataFrame(
        {
            "perm_mean": g["perm"].mean(),
            "perm_std": g["perm"].std(ddof=1),
            "gain_mean": g["gain"].mean(),
        }
    )
    return out.sort_values("perm_mean", ascending=False)


# ---------------------------------------------------------------- Hauptfunktion


def build_ml_report(ledger_path, out_path, horizon: int = 5, n_jobs: int | None = None) -> dict:
    settings = load_settings()
    n_jobs = int(settings.get("n_jobs", 1)) if n_jobs is None else n_jobs
    snap = _snapshot_id()
    universe = load_universe()
    group_of = {u["symbol"]: u["group"] for u in universe}
    costs = {u["symbol"]: CostModel.from_config(u["cost_profile"]) for u in universe}
    prices = load_prices(include_holdout=False)
    rets = {
        str(sym): sub.sort_values("date").set_index("date")["ret"].astype(float)
        for sym, sub in prices.groupby("symbol")
    }
    data = build_panel(prices, horizon, groups=group_of)
    splitter = _splitter()
    grid = model_grid(n_jobs)
    ledger = Ledger(Path(ledger_path))

    preds: dict[str, pd.DataFrame] = {}
    for name, (factory, _) in grid.items():
        preds[name] = walk_forward_predict(data, factory, splitter)

    cls_total, cls_group, cls_fold = _classification_tables(preds, horizon)

    # Strategien (Kostenmultiplikatoren ×1/×2/×4)
    nets: dict[tuple[str, str, float], dict] = {}  # (model, portfolio, mult) -> {model, bh}
    turn: dict[tuple[str, str], dict[str, float]] = {}
    port_syms = {
        p: [s for s in sorted(set(preds[next(iter(preds))]["symbol"])) if group_of.get(s) in grp]
        for p, grp in PORTFOLIOS.items()
    }
    for name, pred in preds.items():
        for m in COST_MULTS:
            mn, bn, tn = _symbol_nets(pred, rets, costs, m)
            for p, syms in port_syms.items():
                pm, pb = _portfolio(mn, syms), _portfolio(bn, syms)
                if pm is None:
                    continue
                nets[(name, p, m)] = {"model": pm, "bh": pb}
                if m == 1.0:
                    turn[(name, p)] = {
                        "model": float(np.mean([tn[s] for s in syms if s in tn])),
                    }
    if not any(k[1] == "etf_ew" for k in nets):
        raise RuntimeError("Keine ETF-Symbole im Panel; Portfolio etf_ew nicht berechenbar")

    # Ledger: je Modell ein Versuch (ETF-EW netto)
    for name, (_, params) in grid.items():
        net = nets[(name, "etf_ew", 1.0)]["model"]
        metrics = summarize(net.to_numpy()) | {
            "auc": float(cls_total.set_index("model").loc[name, "auc"])
        }
        full = dict(params) | {
            "version": 1,
            "horizon": horizon,
            "splitter": SPLITTER_DESC,
            "threshold": "train_base_rate",
            "portfolio": "etf_ew",
        }
        ledger.log(FAM_ML, f"{name}_etf_ew", full, metrics, snap)
    fam = ledger.family_stats(FAM_ML, snap)
    rules = ledger.family_stats(FAM_RULES, snap)
    n_fam, var_fam = fam["n_trials"], fam["sr_variance"]
    n_cons = n_fam + rules["n_trials"]
    # Var(SR) über ALLE Richtungs-Versuche (ML + Trendregeln) dieses Datenstands
    srs_all = [
        r["metrics"].get("sr_period")
        for r in ledger.records()
        if r["family"] in (FAM_ML, FAM_RULES) and r["data_snapshot"] == snap
    ]
    srs_all = [x for x in srs_all if x is not None and np.isfinite(x)]
    var_cons = float(np.var(srs_all, ddof=1)) if len(srs_all) > 1 else var_fam

    # Strategie-Tabelle
    rows, tests = [], []
    for p in PORTFOLIOS:
        if (next(iter(grid)), p, 1.0) not in nets:
            continue
        bh = nets[(next(iter(grid)), p, 1.0)]["bh"]
        sb = summarize(bh.to_numpy())
        rows.append(
            {
                "portfolio": p,
                "strategy": BH,
                "sharpe_ann": sb["sharpe_ann"],
                "ann_return": sb["ann_return"],
                "max_drawdown": sb["max_drawdown"],
                "turnover_pa": np.nan,
                "psr_0": sb["psr_0"],
                "dsr": np.nan,
                "dsr_conservative": np.nan,
                "n_family": n_fam,
                "n_conservative": n_cons,
                "sr_diff_z": np.nan,
                "sr_diff_p": np.nan,
                "diff_ret_pa": np.nan,
            }
        )
        for name in grid:
            net = nets[(name, p, 1.0)]["model"]
            s = summarize(net.to_numpy(), n_fam, var_fam)
            cons = deflated_sharpe_ratio(
                s["sr_period"], s["n_obs"], n_cons, var_cons, s["skew"], s["kurtosis"]
            )
            sd = sharpe_difference_test(net.to_numpy(), bh.to_numpy())
            tests.append(sd["p"])
            rows.append(
                {
                    "portfolio": p,
                    "strategy": name,
                    "sharpe_ann": s["sharpe_ann"],
                    "ann_return": s["ann_return"],
                    "max_drawdown": s["max_drawdown"],
                    "turnover_pa": turn[(name, p)]["model"],
                    "psr_0": s["psr_0"],
                    "dsr": s["dsr"],
                    "dsr_conservative": cons,
                    "n_family": n_fam,
                    "n_conservative": n_cons,
                    "sr_diff_z": sd["z"],
                    "sr_diff_p": sd["p"],
                    "diff_ret_pa": float((net - bh).mean() * 252),
                }
            )
    strategy = pd.DataFrame(rows)
    mask = strategy["strategy"] != BH
    holm = np.full(len(strategy), False)
    holm[mask.to_numpy()] = holm_reject(np.asarray(tests), 0.05)
    strategy["holm"] = holm
    strategy["n_tests"] = len(tests)

    # PBO (ETF-EW: Modelle + B&H)
    cols = {n: nets[(n, "etf_ew", 1.0)]["model"] for n in grid}
    cols[BH] = nets[(next(iter(grid)), "etf_ew", 1.0)]["bh"]
    mat = pd.DataFrame(cols).dropna()
    pbo = probability_of_backtest_overfitting(mat.to_numpy(), n_splits=10)["pbo"]

    # Kostensensitivität (ETF-EW)
    cs_rows = []
    for name in grid:
        cs_rows.append(
            {
                "strategy": name,
                **{
                    f"x{m:g}": summarize(nets[(name, "etf_ew", m)]["model"].to_numpy())[
                        "sharpe_ann"
                    ]
                    for m in COST_MULTS
                },
            }
        )
    first = next(iter(grid))
    cs_rows.append(
        {
            "strategy": BH,
            **{
                f"x{m:g}": summarize(nets[(first, "etf_ew", m)]["bh"].to_numpy())["sharpe_ann"]
                for m in COST_MULTS
            },
        }
    )
    cost_df = pd.DataFrame(cs_rows)

    # Feature-Wichtigkeit (eigene Schleife, dieselben Splits)
    imp: dict[str, pd.DataFrame] = {}
    for name, (factory, _) in grid.items():
        long, _ = permutation_importance_by_fold(data, factory, splitter)
        imp[name] = _importance_summary(long)

    commit = git_commit()
    md = _render(
        cls_total,
        cls_group,
        cls_fold,
        strategy,
        pbo,
        cost_df,
        imp,
        snap,
        commit,
        horizon,
        n_fam,
        n_cons,
        list(grid),
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return {
        "classification": cls_total,
        "by_group": cls_group,
        "by_fold": cls_fold,
        "strategy": strategy,
        "pbo": pbo,
        "cost_sensitivity": cost_df,
        "importance": imp,
        "predictions": preds,
        "portfolio_nets": {k: v for k, v in nets.items() if k[2] == 1.0},
        "family": fam,
        "snapshot_id": snap,
        "report_path": out_path,
    }


# ---------------------------------------------------------------- Rendering


def _auc_cell(r) -> str:
    if not np.isfinite(r["auc_lo"]):
        return fmt(r["auc"], 3)
    return f"{r['auc']:.3f} [{r['auc_lo']:.3f}; {r['auc_hi']:.3f}]"


def _cls_header() -> list[str]:
    return ["AUC [95-%-KI]", "Acc", "Acc naiv", "LogLoss", "LogLoss naiv", "Brier", "Brier naiv"]


def _cls_cells(r) -> list[str]:
    return [
        _auc_cell(r),
        fmt(r["acc"], 3),
        fmt(r["acc_naive"], 3),
        fmt(r["logloss"], 4),
        fmt(r["logloss_naive"], 4),
        fmt(r["brier"], 4),
        fmt(r["brier_naive"], 4),
    ]


def _render(
    total, group, fold, strategy, pbo, cost, imp, snap, commit, horizon, n_fam, n_cons, models
) -> str:
    now = datetime.now(UTC)
    L = [
        "# ML-Bericht (M4): Richtungsprognose",
        "",
        f"- Snapshot-ID: `{snap}`",
        f"- Git-Commit: `{commit}`",
        f"- Erstellt: {now:%Y-%m-%d %H:%M:%S} UTC",
        "- Hold-out ausgeschlossen: Daten ab dem Hold-out-Start (config/settings.yaml) "
        "wurden nicht gelesen.",
        "- Keine Anlageberatung. Forschungsergebnis auf historischen Daten.",
        "",
        "## Design",
        "",
        f"- Ziel: y = 1[r(t, t+{horizon}] > 0], kumulierte Rendite über {horizon} Handelstage "
        "je Symbol; Samples sind (Datum, Symbol).",
        f"- Features ({len(REGISTRY)}, kausal je Symbol): " + ", ".join(REGISTRY) + ".",
        "- Validierung: Walk-forward über Kalenderdaten, 12 Blöcke, die ersten 4 nur Training "
        "(expandierend), Purge der Train-Samples mit Label-Überlappung; Modelle pro Fold neu "
        "gefittet.",
        "- Handelsschwelle: long, wenn P(y=1) größer als die Basisrate im Train-Fold, sonst "
        "flat (kein Short, kein Hebel). Naive Referenz: stets die Mehrheitsklasse des Trainings.",
        "- Kosten: Profil je Symbol aus config/costs.yaml; Signal aus Daten bis t, Position ab "
        "t+1. Portfolios: Mittel der Netto-Tagesrenditen über die Symbole (gleichgewichtet).",
        f"- Modelle (je ein Ledger-Versuch, Familie `{FAM_ML}`, N = {n_fam}): " + ", ".join(models),
        "",
        "## Klassifikation (gesamt, Out-of-Sample)",
        "",
        "AUC-Konfidenzintervall per Block-Bootstrap über die Zeit. Log-Loss und Brier gegen die "
        "Konstante *Basisrate des Train-Folds*; kleiner ist besser. Acc: Trefferquote "
        "(P > 0,5) bzw. naive Mehrheitsklasse.",
        "",
    ]
    L += md_table(
        ["Modell", *_cls_header(), "N"],
        [[r["model"], *_cls_cells(r), str(r["n"])] for _, r in total.iterrows()],
    )
    L += ["### Je Gruppe", ""]
    L += md_table(
        ["Gruppe", "Modell", *_cls_header(), "N"],
        [[r["group"], r["model"], *_cls_cells(r), str(r["n"])] for _, r in group.iterrows()],
    )
    L += [
        "### Je Fold (Robustheit über die Zeit)",
        "",
        "AUC je Walk-forward-Testblock.",
        "",
    ]
    wide = fold.pivot(index="fold", columns="model", values="auc").reindex(columns=models)
    span = fold.groupby("fold").agg(start=("start", "min"), end=("end", "max"), n=("n", "first"))
    rows = [
        [
            str(f),
            f"{span.loc[f, 'start']:%Y-%m-%d} bis {span.loc[f, 'end']:%Y-%m-%d}",
            str(span.loc[f, "n"]),
            *[fmt(wide.loc[f, m], 3) for m in models],
        ]
        for f in wide.index
    ]
    L += md_table(["Fold", "Zeitraum", "N", *models], rows)
    L.append(
        "Folds mit AUC > 0,5: "
        + ", ".join(f"{m} {int((wide[m] > 0.5).sum())}/{len(wide)}" for m in models)
        + "."
    )
    L.append("")
    L += [
        "## Strategie (netto nach Kosten)",
        "",
        "Sharpe annualisiert (252 Tage, ohne Zinsabzug), Rendite/MDD netto. Turnover p.a. als "
        "Mittel der Symbol-Turnover. DSR (N Familie): Deflation mit den Versuchen der Familie "
        f"`{FAM_ML}` (N = {n_fam}) und deren Var(SR). **DSR konservativ** (alle bisherigen "
        f"Richtungs-Versuche): N = {n_cons} = ML-Familie + `{FAM_RULES}`, "
        "Var(SR) über alle diese Versuche. "
        "Sharpe-Diff: Test gegen Buy-and-Hold im selben Fenster (Jobson-Korkie/Memmel), "
        "z-Wert und p; Holm-Korrektur über alle Modell×Portfolio-Tests. Für die "
        "Large-Cap-Portfolios sind die Versuche nicht im Ledger; N bezieht sich auf die "
        "ETF-Versuche.",
        "",
    ]
    for p in PORTFOLIOS:
        sub = strategy[strategy["portfolio"] == p]
        if sub.empty:
            continue
        L += [f"### {PORTFOLIO_LABEL[p]}", ""]
        rows = []
        for _, r in sub.iterrows():
            rows.append(
                [
                    r["strategy"],
                    fmt(r["sharpe_ann"]),
                    fmt(r["ann_return"], 1, True),
                    fmt(r["max_drawdown"], 1, True),
                    fmt(r["turnover_pa"]),
                    fmt(r["psr_0"]),
                    fmt(r["dsr"]),
                    fmt(r["dsr_conservative"]),
                    fmt(r["sr_diff_z"]),
                    fmt(r["sr_diff_p"], 3),
                    "-" if r["strategy"] == BH else ("ja" if r["holm"] else "nein"),
                    fmt(r["diff_ret_pa"], 2, True),
                ]
            )
        L += md_table(
            [
                "Modell",
                "Sharpe",
                "Ann. Rendite",
                "MDD",
                "Turnover p.a.",
                "PSR(0)",
                f"DSR (N={n_fam})",
                f"DSR konservativ (N={n_cons})",
                "Sharpe-Diff z",
                "p",
                "Holm",
                "Diff.-Rendite p.a.",
            ],
            rows,
        )
    L += [
        "## PBO",
        "",
        "CSCV (10 Blöcke) über die Netto-Tagesrenditen des ETF-Portfolios von "
        f"{len(models)} Modellen und Buy-and-Hold.",
        "",
        f"PBO = {fmt(pbo)}",
        "",
        "## Kostensensitivität",
        "",
        "Annualisierte Netto-Sharpe des ETF-Portfolios bei Kostenmultiplikator ×1/×2/×4.",
        "",
    ]
    L += md_table(
        ["Strategie", "×1", "×2", "×4"],
        [[r["strategy"], fmt(r["x1"]), fmt(r["x2"]), fmt(r["x4"])] for _, r in cost.iterrows()],
    )
    L += [
        "## Feature-Wichtigkeit",
        "",
        "Permutation-Importance je Fold auf den Testdaten (Verlust an AUC, 3 Wiederholungen), "
        "Mittel ± Std über Folds. Bei LightGBM zusätzlich die mittlere normierte Gain-Importance.",
        "",
    ]
    for name in models:
        L += [f"### {name}", ""]
        top = imp[name].head(8)
        has_gain = top["gain_mean"].notna().any()
        head = ["Feature", "Perm. (Mittel ± Std)"] + (["Gain (normiert)"] if has_gain else [])
        rows = [
            [
                f,
                f"{r['perm_mean']:+.4f} ± {fmt(r['perm_std'], 4)}",
                *([fmt(r["gain_mean"], 3)] if has_gain else []),
            ]
            for f, r in top.iterrows()
        ]
        L += md_table(head, rows)
    L += ["## Einordnung", "", interpretation(INTERPRETATION, snap), ""]
    return "\n".join(L)
