"""Datenqualitätsbericht (Markdown, deutsch)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quant.data.quality import AUX_CHECKS, CHECKS, history_start

MAX_DETAILS = 10


def write_quality_report(
    prices: pd.DataFrame,
    universe: list[dict],
    findings: dict[str, list[dict]],
    snapshot_id: str,
    out_path: Path,
    holdout_start: str | None = None,
    created: datetime | None = None,
    aux: pd.DataFrame | None = None,
    aux_findings: dict[str, list[dict]] | None = None,
) -> Path:
    created = created or datetime.now(UTC)
    info = {u["symbol"]: u for u in universe}
    lines = [
        "# Datenqualitätsbericht",
        "",
        f"- Snapshot-ID: `{snapshot_id}`",
        f"- Erstellt: {created:%Y-%m-%d %H:%M:%S} UTC",
    ]
    if holdout_start:
        lines.append(f"- Hinweis: Daten ab {holdout_start} (Hold-out) sind nicht berücksichtigt.")
    lines += [
        "",
        "## Übersicht je Symbol",
        "",
        "| Symbol | Gruppe | Survivorship | Erster Tag | Letzter Tag | Zeilen | "
        + " | ".join(CHECKS)
        + " |",
        "|" + "---|" * (6 + len(CHECKS)),
    ]
    symbols = sorted(findings)
    for sym in symbols:
        sub = prices[prices["symbol"] == sym]
        u = info.get(sym, {})
        last = "-" if sub.empty else pd.to_datetime(sub["date"]).max().strftime("%Y-%m-%d")
        counts = [str(sum(1 for f in findings[sym] if f["check"] == c)) for c in CHECKS]
        lines.append(
            f"| {sym} | {u.get('group', '-')} | {u.get('survivorship', '-')} | "
            f"{history_start(sub) or '-'} | {last} | {len(sub)} | " + " | ".join(counts) + " |"
        )
    lines += ["", "## Details", ""]
    for sym in symbols:
        fs = findings[sym]
        if not fs:
            continue
        lines += [f"### {sym}", ""]
        for c in CHECKS:
            sel = [f for f in fs if f["check"] == c]
            if not sel:
                continue
            lines.append(f"**{c}** ({len(sel)} Fundstellen, max. {MAX_DETAILS} gezeigt)")
            lines.append("")
            for f in sel[:MAX_DETAILS]:
                lines.append(f"- {f['date'] or '-'} [{f['severity']}]: {f['detail']}")
            lines.append("")
    if all(not v for v in findings.values()):
        lines.append("Keine Auffälligkeiten.")
        lines.append("")
    if aux is not None and aux_findings is not None:
        lines += [
            "## Hilfsreihen",
            "",
            "Nicht handelbar, nicht in prices.parquet; geprüft werden nur Lücken, NaN, Ausreißer "
            "(kein Volumen).",
            "",
            "| Symbol | Erster Tag | Letzter Tag | Zeilen | " + " | ".join(AUX_CHECKS) + " |",
            "|" + "---|" * (4 + len(AUX_CHECKS)),
        ]
        for sym in sorted(aux_findings):
            sub = aux[aux["symbol"] == sym]
            d = pd.to_datetime(sub["date"])
            first = "-" if sub.empty else d.min().strftime("%Y-%m-%d")
            last = "-" if sub.empty else d.max().strftime("%Y-%m-%d")
            counts = [str(sum(1 for f in aux_findings[sym] if f["check"] == c)) for c in AUX_CHECKS]
            lines.append(f"| {sym} | {first} | {last} | {len(sub)} | " + " | ".join(counts) + " |")
        lines.append("")
        for sym in sorted(aux_findings):
            for f in aux_findings[sym][:MAX_DETAILS]:
                lines.append(
                    f"- {sym} {f['date'] or '-'} [{f['check']}/{f['severity']}]: {f['detail']}"
                )
        lines.append("")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
