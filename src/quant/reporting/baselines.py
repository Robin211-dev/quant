"""M3-Baselines-Bericht: Buy-and-Hold, Trendregeln und Volatilitätsmodelle (Markdown, deutsch)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from quant.backtest.engine import CostModel, run_backtest
from quant.backtest.strategies import MAX_WARMUP, RULES, buy_and_hold
from quant.config import load_settings, load_universe
from quant.data.load import load_prices
from quant.reporting.common import fmt as _fmt
from quant.reporting.common import git_commit as _git_commit
from quant.reporting.common import interpretation
from quant.reporting.common import md_table as _md_table
from quant.reporting.common import snapshot_id as _snapshot_id
from quant.validation.ledger import Ledger
from quant.validation.metrics import (
    deflated_sharpe_ratio,
    holm_reject,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    return_moments,
    sharpe,
    sharpe_difference_test,
    summarize,
)

FAM_RULES = "trend_rules_v1"
FAM_BH = "buy_and_hold_v1"
FAM_VOL = "vol_models_v1"
BH = "buy_and_hold"
VOL_MODELS = ("garch", "gjr", "ewma", "hist21")


def _vol_funcs():
    from quant.models.vol.evaluate import vol_evaluation, vol_forecasts

    return vol_forecasts, vol_evaluation


def _targets(price: pd.Series) -> dict[str, pd.Series]:
    out = {BH: buy_and_hold(price)}
    for name, (fn, params) in RULES.items():
        out[name] = fn(price, **params)
    return out


def _run_symbol_backtests(prices: pd.DataFrame, universe: list[dict]):
    """Je Symbol: gemeinsames Fenster ab erstem Tag mit allen definierten Regeln."""
    runs: dict[str, dict] = {}
    for u in universe:
        sym = u["symbol"]
        sub = prices[prices["symbol"] == sym].sort_values("date").set_index("date")
        if len(sub) <= MAX_WARMUP + 2:
            continue
        price = sub["adj_close"].astype(float)
        ret = sub["ret"].astype(float)
        targets = _targets(price)
        start = MAX_WARMUP - 1  # erster Index, an dem SMA200 definiert ist
        ret_w = ret.iloc[start:].fillna(0.0)
        base_cost = CostModel.from_config(u["cost_profile"])
        runs[sym] = {
            "info": u,
            "ret": ret_w,
            "targets": {k: v.iloc[start:] for k, v in targets.items()},
            "cost": base_cost,
        }
    return runs


def build_baselines_report(
    ledger_path,
    out_path,
    cost_multipliers=(0, 1, 2, 4),
    n_jobs: int | None = None,
) -> dict:
    settings = load_settings()
    n_jobs = int(settings.get("n_jobs", 1)) if n_jobs is None else n_jobs
    snapshot_id = _snapshot_id()
    universe = load_universe()
    prices = load_prices(include_holdout=False)
    ledger = Ledger(Path(ledger_path))
    runs = _run_symbol_backtests(prices, universe)
    strategies = [BH, *RULES]

    # Durchlauf 1: backtesten und loggen
    nets: dict[tuple[str, str, float], pd.Series] = {}
    results: dict[tuple[str, str], object] = {}
    for sym, run in runs.items():
        for strat in strategies:
            for m in cost_multipliers:
                res = run_backtest(run["targets"][strat], run["ret"], run["cost"].scaled(m))
                nets[(sym, strat, float(m))] = res.net
                if float(m) == 1.0:
                    results[(sym, strat)] = res
            net = nets[(sym, strat, 1.0)] if (sym, strat, 1.0) in nets else None
            if net is None:  # cost_multipliers ohne 1 → Hauptlauf trotzdem mit ×1
                res = run_backtest(run["targets"][strat], run["ret"], run["cost"])
                nets[(sym, strat, 1.0)] = res.net
                results[(sym, strat)] = res
                net = res.net
            if strat == BH:
                fam, name, params = FAM_BH, f"buy_and_hold_{sym}", {}
            else:
                fam, name = FAM_RULES, f"{strat}_{sym}"
                params = dict(RULES[strat][1]) | {"rule": strat}
            params |= {"version": 1, "symbol": sym, "cost_multiplier": 1}
            ledger.log(fam, name, params, summarize(net.to_numpy()), snapshot_id)

    # Durchlauf 2: DSR mit Familienstatistik
    fstats = {f: ledger.family_stats(f, snapshot_id) for f in (FAM_BH, FAM_RULES)}
    rows = []
    for (sym, strat), res in results.items():
        fam = FAM_BH if strat == BH else FAM_RULES
        s = summarize(res.net.to_numpy(), fstats[fam]["n_trials"], fstats[fam]["sr_variance"])
        rows.append(
            {
                "group": runs[sym]["info"]["group"],
                "symbol": sym,
                "strategy": strat,
                "sharpe_ann": s["sharpe_ann"],
                "ann_return": s["ann_return"],
                "max_drawdown": s["max_drawdown"],
                "turnover_pa": res.annual_turnover,
                "psr_0": s["psr_0"],
                "dsr": s["dsr"],
                "n_family": fstats[fam]["n_trials"],
                "n_obs": s["n_obs"],
            }
        )
    results_df = pd.DataFrame(rows)

    # PBO je Symbol
    pbo_rows = []
    for sym, run in runs.items():
        mat = np.column_stack([nets[(sym, s, 1.0)].to_numpy() for s in strategies])
        pbo = probability_of_backtest_overfitting(mat, n_splits=10)["pbo"]
        pbo_rows.append({"group": run["info"]["group"], "symbol": sym, "pbo": pbo})
    pbo_df = pd.DataFrame(pbo_rows)

    # Kostensensitivität
    cs_rows = []
    for (sym, strat, m), net in nets.items():
        s = summarize(net.to_numpy())
        cs_rows.append(
            {
                "group": runs[sym]["info"]["group"],
                "strategy": strat,
                "multiplier": m,
                "sharpe_ann": s["sharpe_ann"],
            }
        )
    cost_df = (
        pd.DataFrame(cs_rows)
        .groupby(["group", "strategy", "multiplier"], sort=False)["sharpe_ann"]
        .mean()
        .unstack("multiplier")
    )

    # Volatilität
    vol_forecasts, vol_evaluation = _vol_funcs()
    vol_syms = list(runs)
    vol_rets = {
        s: prices[prices["symbol"] == s].sort_values("date").set_index("date")["ret"].dropna()
        for s in vol_syms
    }
    fcs = Parallel(n_jobs=n_jobs)(delayed(vol_forecasts)(vol_rets[s]) for s in vol_syms)
    vol_rows = []
    for sym, fc in zip(vol_syms, fcs, strict=True):
        ev = vol_evaluation(fc)
        for model in ev.index:
            r = ev.loc[model]
            vol_rows.append(
                {
                    "symbol": sym,
                    "model": model,
                    "qlike": float(r["qlike"]),
                    "mse": float(r["mse"]),
                    "dm_stat": float(r["dm_stat_vs_ewma"]),
                    "dm_pvalue": float(r["dm_pvalue_vs_ewma"]),
                    "n_obs": int(r["n_obs"]),
                }
            )
            ledger.log(
                FAM_VOL,
                f"{model}_{sym}",
                # version 2: Konfiguration explizit protokolliert (v1-Einträge EXP-0155…0242
                # hatten dieselbe Konfiguration, aber ohne diese Felder)
                {
                    "version": 2,
                    "symbol": sym,
                    "model": str(model),
                    "min_train": 1000,
                    "refit_every": 21,
                    "dist": "normal",
                    "scale": 100.0,
                },
                {
                    "sr_period": None,
                    "n_obs": int(r["n_obs"]),
                    "qlike": float(r["qlike"]),
                    "mse": float(r["mse"]),
                },
                snapshot_id,
            )
    vol_df = pd.DataFrame(vol_rows)
    vol_summary = _vol_summary(vol_df)

    excess_df = _excess_vs_bh(nets, runs)
    cash = _load_cash_rate()
    robust_df = _robustness(runs, cash)

    commit = _git_commit()
    md = _render(
        results_df,
        pbo_df,
        cost_df,
        vol_df,
        vol_summary,
        snapshot_id,
        commit,
        universe,
        runs,
        cost_multipliers,
        excess_df,
    )
    head, sep, tail = md.partition("\n## Einordnung")
    md = head + "\n" + "\n".join(_render_robustness(robust_df, cash is not None)) + sep + tail
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return {
        "results": results_df,
        "pbo": pbo_df,
        "excess": excess_df,
        "robustness": robust_df,
        "cost_sensitivity": cost_df,
        "vol": vol_df,
        "vol_summary": vol_summary,
        "snapshot_id": snapshot_id,
        "report_path": out_path,
    }


def _load_cash_rate() -> pd.Series | None:
    """Täglicher USD-Geldmarktsatz aus ^IRX (Hilfsreihe), falls vorhanden; sonst None."""
    try:
        from quant.data.load import cash_rate_daily_usd

        return cash_rate_daily_usd()
    except Exception:  # Hilfsreihe fehlt/noch nicht geladen → Abschnitt ohne Zins
        return None


def _robustness(runs: dict, cash: pd.Series | None) -> pd.DataFrame:
    """Sensitivität (deskriptiv, NICHT im Ledger): Ausführung einen Tag später (lag=1) und
    Geldmarktzins auf den nicht investierten Anteil (nur USD-Titel; Satz an t gilt für t→t+1,
    da ret[t] die Rendite t-1→t ist, wird der Satz um 1 verschoben)."""
    rows = []
    for sym, run in runs.items():
        ret, cost = run["ret"], run["cost"]
        usd = run["info"].get("currency", "USD") == "USD"
        rf = None
        if cash is not None and usd:
            rf = cash.reindex(ret.index.union(cash.index)).ffill().reindex(ret.index)
            rf = rf.shift(1).fillna(0.0)  # Satz von t-1 gilt für ret[t] (Rendite t-1→t)
        bh = run_backtest(run["targets"][BH], ret, cost)
        bh_net = bh.net + (rf * (1.0 - bh.held) if rf is not None else 0.0)
        sr_bh = sharpe(bh_net.to_numpy(), 252)
        for name, tgt in run["targets"].items():
            if name == BH:
                continue
            base = run_backtest(tgt, ret, cost)
            lag1 = run_backtest(tgt, ret, cost, lag=1)
            row = {
                "symbol": sym,
                "group": run["info"]["group"],
                "rule": name,
                "sr_base": sharpe(base.net.to_numpy(), 252),
                "sr_lag1": sharpe(lag1.net.to_numpy(), 252),
                "sr_bh": sr_bh,
                "sr_cash": np.nan,
            }
            if rf is not None:
                row["sr_cash"] = sharpe((base.net + rf * (1.0 - base.held)).to_numpy(), 252)
            rows.append(row)
    return pd.DataFrame(rows)


def _render_robustness(rb: pd.DataFrame, has_cash: bool) -> list[str]:
    L = [
        "## Robustheit: Ausführungsverzögerung und Geldmarktzins",
        "",
        "Deskriptiv, nicht im Versuchszähler: gleiche Regeln, (a) Ausführung einen Handelstag "
        "später (`lag=1`), (b) Zins auf den nicht investierten Anteil (13-Wochen-T-Bill ^IRX, "
        "nur USD-Titel; für Xetra-Titel liegt keine EUR-Zinsreihe vor). Buy-and-Hold mit "
        "demselben Zins. Mittelwerte der annualisierten Netto-Sharpe über die Symbole der Gruppe; "
        '„> B&H" = Anzahl Symbole, in denen die Regel die Sharpe von Buy-and-Hold übertrifft '
        "(ohne Test, rein beschreibend).",
        "",
    ]
    if not has_cash:
        L += ["*Zinsreihe ^IRX nicht verfügbar – Spalte (b) leer.*", ""]
    rows = []
    for (g, rule), d in rb.groupby(["group", "rule"], sort=False):
        rows.append(
            [
                g,
                rule,
                str(len(d)),
                _fmt(d["sr_base"].mean()),
                _fmt(d["sr_lag1"].mean()),
                _fmt(d["sr_cash"].mean()) if d["sr_cash"].notna().any() else "–",
                _fmt(d["sr_bh"].mean()),
                f"{int((d['sr_base'] > d['sr_bh']).sum())} / "
                f"{int((d['sr_lag1'] > d['sr_bh']).sum())} / "
                + (
                    str(int((d["sr_cash"] > d["sr_bh"]).sum()))
                    if d["sr_cash"].notna().any()
                    else "–"
                ),
            ]
        )
    L.extend(
        _md_table(
            [
                "Gruppe",
                "Regel",
                "N",
                "SR Basis",
                "SR lag=1",
                "SR mit Zins",
                "SR B&H",
                "> B&H (Basis/lag1/Zins)",
            ],
            rows,
        )
    )
    return [*L, ""]


def _vol_summary(vol_df: pd.DataFrame) -> dict:
    n_sym = int(vol_df["symbol"].nunique()) if len(vol_df) else 0
    out: dict = {"n_symbols": n_sym}
    ewma = vol_df[vol_df["model"] == "ewma"].set_index("symbol")["qlike"]
    tested = vol_df[vol_df["model"].isin(["garch", "gjr"])]
    out["n_tests"] = int(tested["dm_pvalue"].notna().sum())
    holm_sig = holm_reject(tested["dm_pvalue"].to_numpy(), 0.05)
    tested = tested.assign(holm_sig=holm_sig)
    for model in ("garch", "gjr"):
        d = tested[tested["model"] == model].set_index("symbol")
        better = d["qlike"] < ewma.reindex(d.index)
        for tag, sig in (("", d["dm_pvalue"] < 0.05), ("_holm", d["holm_sig"])):
            out[f"{model}_beats{tag}"] = int((sig & better).sum())
            out[f"{model}_loses{tag}"] = int((sig & ~better).sum())
    return out


def _excess_vs_bh(nets: dict, runs: dict) -> pd.DataFrame:
    """Differenzrendite Regel − Buy-and-Hold (beide netto, gleiches Fenster).

    Prüft „besser als Buy-and-Hold" statt „SR > 0". DSR deflationiert mit N = Anzahl
    Regel×Symbol-Kombinationen und der Varianz ihrer Differenz-SR. Kein neuer Versuch
    im Ledger: gleiche Auswahlmenge, nur schärfere Fragestellung.
    """
    rows = []
    for sym, run in runs.items():
        bh = nets[(sym, BH, 1.0)]
        for strat in RULES:
            rule = nets[(sym, strat, 1.0)]
            diff = (rule - bh).to_numpy()
            m = return_moments(diff)
            sd = sharpe_difference_test(rule.to_numpy(), bh.to_numpy())
            rows.append(
                {
                    "group": run["info"]["group"],
                    "symbol": sym,
                    "strategy": strat,
                    **m,
                    "sr_diff_ann": (sd["sr_a"] - sd["sr_b"]) * np.sqrt(252),
                    "sr_diff_z": sd["z"],
                    "sr_diff_p": sd["p"],
                }
            )
    df = pd.DataFrame(rows)
    n, var = len(df), float(df["sr"].var(ddof=1))
    df["sharpe_ann"] = df["sr"] * np.sqrt(252)
    df["psr_0"] = [
        probabilistic_sharpe_ratio(r.sr, r.n_obs, r.skew, r.kurtosis) for r in df.itertuples()
    ]
    df["dsr"] = [
        deflated_sharpe_ratio(r.sr, r.n_obs, n, var, r.skew, r.kurtosis) for r in df.itertuples()
    ]
    df["n_trials"] = n
    df["sr_diff_holm"] = holm_reject(df["sr_diff_p"].to_numpy(), 0.05)
    return df


def _render(results, pbo, cost, vol, vs, snapshot_id, commit, universe, runs, mults, excess) -> str:
    now = datetime.now(UTC)
    L = [
        "# Baselines-Bericht (M3)",
        "",
        f"- Snapshot-ID: `{snapshot_id}`",
        f"- Git-Commit: `{commit}`",
        f"- Erstellt: {now:%Y-%m-%d %H:%M:%S} UTC",
        "- Hold-out ausgeschlossen: Daten ab dem Hold-out-Start (config/settings.yaml) "
        "wurden nicht gelesen.",
        "- Keine Anlageberatung. Forschungsergebnis auf historischen Daten.",
        "",
        "## Methodik",
        "",
        "- Zeitkonvention: Signal aus Daten bis Schluss t, Position ab t+1 (kein Look-ahead); "
        "nur long/flat (0/1), keine Leerverkäufe, kein Hebel.",
        "- Kosten: Profil je Gruppe aus config/costs.yaml (bps je Seite, plus Fixgebühr), "
        "auf jede Umschichtung angewandt; Sharpe ohne Zinsabzug, annualisiert mit 252 Tagen.",
        f"- Auswertungsfenster je Symbol: ab dem ersten Tag, an dem alle Regeln definiert sind "
        f"({MAX_WARMUP} Handelstage Warmup), identisch für Buy-and-Hold.",
        f"- Regeln (je Symbol, Familie `{FAM_RULES}`): " + ", ".join(RULES) + ".",
        "- PSR(0): Wahrscheinlichkeit, dass die wahre Sharpe > 0. DSR: PSR gegen die unter N "
        "Versuchen der Familie erwartete Maximal-Sharpe (N und Var(SR) aus dem Ledger; "
        "Symbole gelten als Versuche).",
        "- Der DSR von Buy-and-Hold (Familie über 22 Symbole) ist nur eingeschränkt "
        "aussagekräftig: Die Symbole sind keine Alternativen einer Strategieauswahl. Er "
        "zeigt lediglich, ob ein Symbol im Rückblick außergewöhnlich gut lief.",
        "",
    ]
    groups = list(dict.fromkeys(u["group"] for u in universe))
    surv = {u["group"]: u["survivorship"] for u in universe}
    for g in groups:
        sub = results[results["group"] == g]
        if sub.empty:
            continue
        L += [f"## Gruppe {g}", ""]
        if g == "us_largecap":
            L += [
                "> **Survivorship-Warnung:** Das Universum besteht aus heute großen Titeln; "
                "gescheiterte Unternehmen fehlen. Ergebnisse sind systematisch optimistisch.",
                "",
            ]
        L.append(f"Survivorship-Bias: {surv[g]}.")
        L.append("")
        rows = []
        for sym in sub["symbol"].unique():
            s2 = sub[sub["symbol"] == sym]
            s2 = pd.concat([s2[s2["strategy"] == BH], s2[s2["strategy"] != BH]])
            for _, r in s2.iterrows():
                rows.append(
                    [
                        sym,
                        r["strategy"],
                        _fmt(r["sharpe_ann"]),
                        _fmt(r["ann_return"], 1, True),
                        _fmt(r["max_drawdown"], 1, True),
                        _fmt(r["turnover_pa"]),
                        _fmt(r["psr_0"]),
                        _fmt(r["dsr"]),
                        str(r["n_family"]),
                    ]
                )
        L += _md_table(
            [
                "Symbol",
                "Strategie",
                "Sharpe netto p.a.",
                "Ann. Rendite",
                "MDD",
                "Turnover p.a.",
                "PSR(0)",
                "DSR",
                "N (Familie)",
            ],
            rows,
        )
    L += [
        "## Differenzrenditen gegen Buy-and-Hold",
        "",
        "Tägliche Netto-Rendite der Regel minus Netto-Rendite von Buy-and-Hold (gleiches "
        "Symbol, gleiches Fenster). Prüft *besser als Buy-and-Hold* statt *SR > 0*. "
        f"DSR mit N = {len(excess)} (alle Regel×Symbol-Kombinationen).",
        "",
    ]
    grp_rows = []
    for g, d in excess.groupby("group", sort=False):
        best = d.loc[d["dsr"].idxmax()]
        grp_rows.append(
            [
                g,
                str(len(d)),
                str(int((d["sharpe_ann"] > 0).sum())),
                f"{d['sharpe_ann'].median():.2f}",
                f"{best['symbol']} {best['strategy']} ({best['dsr']:.2f})",
                str(int((d["dsr"] >= 0.95).sum())),
                str(int((d["sr_diff_ann"] > 0).sum())),
                str(int(((d["sr_diff_p"] < 0.05) & (d["sr_diff_z"] > 0)).sum())),
                str(int((d["sr_diff_holm"] & (d["sr_diff_z"] > 0)).sum())),
                str(int((d["sr_diff_holm"] & (d["sr_diff_z"] < 0)).sum())),
            ]
        )
    L += _md_table(
        [
            "Gruppe",
            "Kombinationen",
            "Differenz-Sharpe > 0",
            "Median Differenz-Sharpe p.a.",
            "Höchster DSR",
            "DSR ≥ 0,95",
            "Sharpe > B&H",
            "davon p < 0,05",
            "davon Holm-signifikant",
            "Holm-signifikant schlechter",
        ],
        grp_rows,
    )
    L += [
        "Spalten 2–6: Differenzrendite (höhere *mittlere* Rendite als B&H?). Spalten 7–10: "
        "Sharpe-Differenz-Test nach Jobson-Korkie/Memmel (höhere *risikoadjustierte* Rendite?), "
        f"Holm-Korrektur über {len(excess)} Tests.",
        "",
    ]
    L += [
        "## PBO (Probability of Backtest Overfitting)",
        "",
        "CSCV über [Buy-and-Hold + 6 Regeln] je Symbol, 10 Blöcke.",
        "",
    ]
    rows = [[r["group"], r["symbol"], _fmt(r["pbo"])] for _, r in pbo.iterrows()]
    L += _md_table(["Gruppe", "Symbol", "PBO"], rows)
    gm = pbo.groupby("group", sort=False)["pbo"].mean()
    L += _md_table(["Gruppe", "Mittel-PBO"], [[g, _fmt(v)] for g, v in gm.items()])
    L += [
        "## Kostensensitivität",
        "",
        "Mittlere annualisierte Netto-Sharpe über die Symbole der Gruppe je Kostenmultiplikator. "
        "**Multiplikator ×0 (keine Kosten) dient nur zur Einordnung und ist kein Ergebnis.**",
        "",
    ]
    ms = [float(m) for m in mults]
    head = ["Gruppe", "Strategie"] + [
        f"×{m:g} (nur Einordnung, kein Ergebnis)" if m == 0 else f"×{m:g}" for m in ms
    ]
    rows = [[g, s] + [_fmt(r.get(m)) for m in ms] for (g, s), r in cost.iterrows()]
    L += _md_table(head, rows)
    L += [
        "## Volatilitätsmodelle",
        "",
        "Ein-Tages-Varianzprognosen (Walk-forward) gegen ret² als Proxy; QLIKE und MSE "
        "(kleiner = besser), Diebold-Mariano-Test gegen EWMA.",
        "",
    ]
    rows = [
        [
            r["symbol"],
            r["model"],
            _fmt(r["qlike"], 4),
            f"{r['mse']:.3e}",
            _fmt(r["dm_stat"]),
            _fmt(r["dm_pvalue"], 3),
            str(r["n_obs"]),
        ]
        for _, r in vol.iterrows()
    ]
    L += _md_table(["Symbol", "Modell", "QLIKE", "MSE", "DM-Stat vs. EWMA", "p-Wert", "N"], rows)
    L += [f"Zusammenfassung ({vs['n_symbols']} Symbole, QLIKE, Diebold-Mariano gegen EWMA):", ""]
    for m in ("garch", "gjr"):
        L.append(
            f"- {m.upper()}: schlägt EWMA in {vs[m + '_beats']} Symbolen (unkorrigiert p < 0,05) "
            f"bzw. {vs[m + '_beats_holm']} (Holm-korrigiert über {vs['n_tests']} Tests); "
            f"unterliegt in {vs[m + '_loses']} bzw. {vs[m + '_loses_holm']}."
        )
    L += ["", "## Einordnung", "", _interpretation(snapshot_id), ""]
    return "\n".join(L)


INTERPRETATION = Path("docs/interpretations/baselines.md")


def _interpretation(snapshot_id: str) -> str:
    return interpretation(INTERPRETATION, snapshot_id)
