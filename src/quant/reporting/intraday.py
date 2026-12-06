"""Einmalige, präregistrierte Intraday-/Overnight-Studie (docs/preregistration-intraday.md).

Läuft GENAU EINMAL: Lock-Datei oder Ledger-Familie ``intraday_v1`` sperren jeden weiteren Lauf.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant.reporting.common import fmt, git_commit, interpretation, md_table
from quant.research.intraday import daytrade_net, nw_mean_test, portfolio, symbol_frames
from quant.validation.ledger import Ledger
from quant.validation.metrics import holm_reject

log = logging.getLogger(__name__)

FAMILY = "intraday_v1"
VERSION = "prereg-2026-12-06"
ALPHA = 0.05
SYMBOLS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ")
PRIMARY = ("2005-01-03", "2024-11-29")
REPLICATION = ("2024-12-02", "2026-12-04")
PV = 1000.0
PV_LARGE = 10000.0
PROFILE = "us_etf"


class StudyAlreadyRun(RuntimeError):
    pass


def _sr(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    sd = a.std(ddof=1) if len(a) > 1 else 0.0
    return float(a.mean() / sd) if sd > 0 else float("nan")


def _stats(x: pd.Series) -> dict:
    a = x.dropna()
    sr = _sr(a)
    return {
        "n": len(a),
        "ann": float(a.mean() * 252) if len(a) else float("nan"),
        "sharpe": sr * np.sqrt(252),
    }


def _describe_period(prices, symbols, period, profile) -> dict:
    start, end = period
    port = portfolio(prices, symbols, start, end)
    frames = symbol_frames(prices, symbols, start, end)
    rows = []
    for name, df in [*frames.items(), ("Portfolio", None)]:
        if df is None:
            on, idy, cc = port["overnight"], port["intraday"], port["cc"]
            invalid = float("nan")
        else:
            ok = df[df["valid"]]
            on, idy, cc = ok["overnight"], ok["intraday"], ok["cc"]
            invalid = float(1 - df["valid"].mean()) if len(df) else float("nan")
        mo, mi, mc = (float(s.mean()) if len(s) else float("nan") for s in (on, idy, cc))
        share = mo / mc if mc and np.isfinite(mc) and mc != 0 else float("nan")
        rows.append(
            {
                "name": name,
                "n": len(on),
                "ann_on": mo * 252,
                "ann_id": mi * 252,
                "ann_cc": mc * 252,
                "share_on": share,
                "sr_on": _stats(on)["sharpe"],
                "sr_id": _stats(idy)["sharpe"],
                "sr_cc": _stats(cc)["sharpe"],
                "invalid": invalid,
            }
        )
    variants = {
        "Tag brutto": port["intraday"] if len(port) else pd.Series(dtype=float),
        "Daytrading netto, 1000 €": daytrade_net(port, profile, PV),
        "Daytrading ohne Fixgebühr": daytrade_net(port, profile, PV, fee_override=0.0),
        "Daytrading netto, 10 000 €": daytrade_net(port, profile, PV_LARGE),
        "Buy-and-Hold (cc)": port["cc"] if len(port) else pd.Series(dtype=float),
    }
    var_rows = [{"name": k, **_stats(v)} for k, v in variants.items()]
    return {"port": port, "rows": rows, "variants": var_rows}


def _plot(port: pd.DataFrame, net: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = {
        "Nur Nacht": port["overnight"],
        "Nur Tag (brutto)": port["intraday"],
        "Daytrading netto (1000 €)": net,
        "Buy-and-Hold": port["cc"],
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, s in series.items():
        ax.plot((1 + s.fillna(0.0)).cumprod().index, (1 + s.fillna(0.0)).cumprod(), label=label)
    ax.set_yscale("log")
    ax.set_ylabel("Wachstum von 1 (log)")
    ax.set_title("Intraday vs. Overnight (Primärzeitraum, gleichgewichtete US-Aktien-ETFs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_intraday_study(
    prices: pd.DataFrame,
    costs_cfg: dict,
    ledger: Ledger,
    snapshot_id: str,
    out_path,
    lock_file: Path = Path("experiments/intraday_v1.lock"),
    interpretation_path="docs/interpretations/intraday.md",
    primary=PRIMARY,
    replication=REPLICATION,
    symbols=SYMBOLS,
) -> dict:
    lock = Path(lock_file)
    if lock.exists() or any(r["family"] == FAMILY for r in ledger.records()):
        raise StudyAlreadyRun(
            "Die Intraday-Studie wurde bereits ausgewertet (Familie intraday_v1). Ein erneuter "
            "Lauf ist laut Präregistrierung nicht zulässig."
        )
    present = set(prices["symbol"].unique())
    missing = [s for s in symbols if s not in present]
    if missing:
        raise ValueError(f"Präregistrierte Symbole fehlen in den Daten: {missing}")
    profile = costs_cfg["profiles"][PROFILE]
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        f"intraday_v1 gestartet {datetime.now(UTC).isoformat(timespec='seconds')} "
        f"snapshot={snapshot_id}\n"
    )
    symbols = list(symbols)
    port = portfolio(prices, symbols, *primary)
    d = port["overnight"] - port["intraday"]
    net = daytrade_net(port, profile, PV)
    h1, h2 = nw_mean_test(d, "greater"), nw_mean_test(net, "greater")
    rej = holm_reject([h1["p"], h2["p"]], ALPHA)
    base = {
        "version": VERSION,
        "symbols": symbols,
        "period": list(primary),
        "alpha": ALPHA,
        "test": "Newey-West one-sided",
    }
    ledger.log(
        FAMILY,
        "ID-H1_overnight_gt_intraday",
        {**base, "definition": "mean(overnight - intraday) > 0"},
        {"sr_period": _sr(d), "n_obs": h1["n"], "t": h1["t"], "p": h1["p"], "mean": h1["mean"]},
        snapshot_id,
    )
    ledger.log(
        FAMILY,
        "ID-H2_daytrade_net_gt_0",
        {
            **base,
            "definition": "mean(daytrade_net) > 0",
            "profile": PROFILE,
            "pv_eur": PV,
            "costs": profile,
        },
        {"sr_period": _sr(net), "n_obs": h2["n"], "t": h2["t"], "p": h2["p"], "mean": h2["mean"]},
        snapshot_id,
    )
    desc = _describe_period(prices, symbols, primary, profile)
    rep = _describe_period(prices, symbols, replication, profile)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    png = out.with_suffix(".png")
    _plot(desc["port"], net, png)
    md = _render(
        h1,
        h2,
        rej,
        desc,
        rep,
        primary,
        replication,
        symbols,
        snapshot_id,
        png.name,
        interpretation_path,
    )
    out.write_text(md, encoding="utf-8")
    return {
        "h1": h1,
        "h2": h2,
        "reject": [bool(r) for r in rej],
        "primary": desc,
        "replication": rep,
    }


def _desc_tables(res: dict) -> list[str]:
    L = md_table(
        [
            "Symbol",
            "N",
            "Nacht p.a.",
            "Tag p.a.",
            "cc p.a.",
            "Anteil Nacht an cc",
            "Sharpe Nacht",
            "Sharpe Tag",
            "Sharpe cc",
            "ungültige Tage",
        ],
        [
            [
                r["name"],
                str(r["n"]),
                fmt(r["ann_on"], 1, True),
                fmt(r["ann_id"], 1, True),
                fmt(r["ann_cc"], 1, True),
                fmt(r["share_on"], 2),
                fmt(r["sr_on"]),
                fmt(r["sr_id"]),
                fmt(r["sr_cc"]),
                fmt(r["invalid"], 1, True),
            ]
            for r in res["rows"]
        ],
    )
    L += md_table(
        ["Variante (Portfolio)", "N", "Rendite p.a. (×252)", "Sharpe p.a."],
        [
            [v["name"], str(v["n"]), fmt(v["ann"], 1, True), fmt(v["sharpe"])]
            for v in res["variants"]
        ],
    )
    return L


def _decision(rej: bool) -> str:
    return "H0 verworfen" if rej else "H0 nicht verworfen"


def _render(
    h1,
    h2,
    rej,
    desc,
    rep,
    primary,
    replication,
    symbols,
    snapshot_id,
    png_name,
    interpretation_path,
) -> str:
    L = [
        "# Intraday gegen Overnight (einmalig, präregistriert)",
        "",
        f"- Snapshot-ID: `{snapshot_id}`",
        f"- Git-Commit: `{git_commit()}`",
        f"- Erstellt: {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC",
        "- Festlegungen: `docs/preregistration-intraday.md`",
        f"- Symbole: {', '.join(symbols)}; Primärzeitraum {primary[0]} bis {primary[1]}",
        "- Keine Anlageberatung.",
        "",
        "## Konfirmatorische Tests (Newey-West, einseitig, α = 0,05, Holm über beide)",
        "",
    ]
    L += md_table(
        [
            "Hypothese",
            "Mittel/Tag",
            "NW-SE",
            "t",
            "p (einseitig)",
            "Lag",
            "N",
            "Entscheidung (Holm)",
        ],
        [
            [
                "ID-H1: E[Nacht − Tag] > 0",
                f"{h1['mean'] * 1e4:+.2f} bp",
                f"{h1['se'] * 1e4:.2f} bp",
                fmt(h1["t"]),
                fmt(h1["p"], 4),
                str(h1["lag"]),
                str(h1["n"]),
                _decision(rej[0]),
            ],
            [
                "ID-H2: E[Daytrading netto] > 0",
                f"{h2['mean'] * 1e4:+.2f} bp",
                f"{h2['se'] * 1e4:.2f} bp",
                fmt(h2["t"]),
                fmt(h2["p"], 4),
                str(h2["lag"]),
                str(h2["n"]),
                _decision(rej[1]),
            ],
        ],
    )
    L += [
        f"**ID-H1:** {_decision(rej[0])}. **ID-H2:** {_decision(rej[1])}.",
        "",
        "## Deskriptiv: Primärzeitraum (kein Versuch im Ledger)",
        "",
        *_desc_tables(desc),
        f"## Deskriptiv: Replikation {replication[0]} bis {replication[1]} "
        "(stützt keine Entscheidung)",
        "",
        *(_desc_tables(rep) if len(rep["port"]) else ["Keine Daten im Replikationszeitraum.", ""]),
        "## Grafik",
        "",
        f"![Kumuliertes Wachstum]({png_name})",
        "",
        "## Einordnung",
        "",
        interpretation(interpretation_path, snapshot_id),
        "",
        "## Hinweise und Grenzen (aus der Präregistrierung)",
        "",
        "- Nur Tagesdaten (Eröffnung/Schluss), keine Intraday-Signale: getestet wird, ob "
        "„tagsüber investiert sein“ an sich etwas bringt.",
        "- Tage mit ungültigem open/high/low werden je Symbol ausgeschlossen; "
        "Anteile siehe Tabelle.",
        "- Ledger-Familie `intraday_v1` mit genau 2 Einträgen; deskriptive Varianten zählen nicht.",
        "- Die Replikation ist rein deskriptiv. Die Studie läuft genau einmal; danach werden "
        "Definitionen, Symbole und Zeiträume nicht angepasst.",
        "- Kosten sind Schätzwerte (`config/costs.yaml`, Profil us_etf).",
        "",
    ]
    return "\n".join(L)


def register_cli(sub) -> None:
    p = sub.add_parser("intraday", help="einmalige, präregistrierte Intraday-/Overnight-Studie")
    p.add_argument(
        "--run-once", action="store_true", required=True, help="Bestätigung (nur einmal!)"
    )


def dispatch(args) -> int:
    from quant.config import load_costs, load_settings, project_root
    from quant.data.load import load_prices
    from quant.reporting.common import snapshot_id

    settings = load_settings()
    root = project_root()
    out = root / settings["reports_dir"] / "intraday.md"
    try:
        run_intraday_study(
            load_prices(include_holdout=True),
            load_costs(),
            Ledger(root / settings["ledger_path"]),
            snapshot_id(),
            out,
            lock_file=root / "experiments/intraday_v1.lock",
            interpretation_path=root / "docs/interpretations/intraday.md",
        )
    except StudyAlreadyRun as exc:
        log.error("%s", exc)
        return 1
    log.info("Bericht geschrieben: %s", out)
    return 0


__all__ = ["StudyAlreadyRun", "dispatch", "register_cli", "run_intraday_study"]
