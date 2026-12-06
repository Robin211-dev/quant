# quant – lokales Research- und Paper-Trading-Werkzeug

Ein lokales Werkzeug, um Prognosemethoden für Aktien und ETFs ehrlich zu evaluieren und Strategien ohne Echtgeld zu testen. Es arbeitet reproduzierbar: Rohdaten werden unveränderlich abgelegt, und jede Auswertung lässt sich aus ihnen und dem Code neu erzeugen.

**Keine Anlageberatung.** Kein Live-Handel, keine Broker-Anbindung. Gehandelt wird nur auf Papier: ein simuliertes Konto, kein Echtgeld.

## Funktionen

- **Daten:** Kursdaten von Yahoo Finance mit Ratenbegrenzung, unveränderlich gespeichert und per Hash geprüft. Daraus wird ein deterministischer Datenstand gebaut. Ein Qualitätsbericht prüft auf Lücken, Ausreißer und Splits.
- **Validierung:** Purged-/Embargo-Kreuzvalidierung und Walk-forward statt zufälliger Splits. Deflated Sharpe Ratio und PBO korrigieren für die Zahl der Versuche, ein Versuchszähler protokolliert jede Variante.
- **Berichte:** Trendregeln und Buy-and-Hold, Volatilitätsmodelle (GARCH/GJR gegen EWMA) sowie ML-Richtungsprognosen (Logit/LightGBM), jeweils nach Kosten.
- **Übersicht und Ranking** aller Titel nach wählbarem Kriterium. Jedes Kriterium gibt an, ob es eine belegte Prognosekraft hat.
- **Paper-Trading:** simuliertes Konto mit Kosten und EUR/USD-Umrechnung, Handel zum Schlusskurs oder zum verzögerten Live-Kurs.
- **Zeitreise:** zeigt, was aus einem Betrag geworden wäre, wenn man an Tag X gekauft und an Tag Y verkauft hätte.
- **Journal-Auswertung:** was sich gelohnt hat, mit Unsicherheitsbereichen, Mehrfachtest-Korrektur und benötigter Stichprobengröße.
- **Regeln:** vorher festlegen, automatisch rückwärts testen und von einem Bot vorwärts im Paper-Konto handeln lassen.
- **Lokale App** (Streamlit) für alle Funktionen.

## Installation

Voraussetzungen sind nur `python3`, `git` und `make`. Alles andere installiert das Projekt in sich selbst unter `.cache/`: uv, Python 3.13 und alle Pakete. Im Home-Verzeichnis wird nichts angelegt.

```sh
make sync            # uv + Python 3.13 + Pakete exakt aus uv.lock (projektlokal)
make test            # Testsuite ohne Netzwerk (inkl. Look-ahead- und Leakage-Tests)
make data            # Kursdaten laden (ratenbegrenzt) und Datenstand bauen
```

`make help` listet alle Befehle. uv bitte nur über `make` oder `bin/uv` aufrufen, damit alle Caches im Projekt bleiben. Lange Rechenjobs laufen automatisch mit `nice -n 19`.

## Benutzung

### App

```sh
make app             # http://127.0.0.1:8501 (nur auf diesem Rechner erreichbar)
```

Die Seiten: Übersicht, Paper-Konto, Zeitreise, Auswertung, Regeln und Studien. Alles gibt es auch auf der Kommandozeile.

### Kommandozeile

| Bereich | Befehl |
|---|---|
| Übersicht | `quant overview --top 5 --by vol_forecast_low [--groups us_etf,xetra_etf]` |
| Konto anlegen | `quant paper new mein --cash 1000 [--broker zero_fee]` |
| Kaufen / Verkaufen | `quant paper buy mein SPY --eur 300 [--live] [--reason "…"] [--rule NAME@vN]`<br>`quant paper sell mein SPY [--qty 0.5] [--live]` |
| Konto ansehen | `quant paper show mein [--live]`, `quant paper trades mein` |
| Positionsgröße | `quant paper size mein SPY --target-risk 0.05` |
| Auswertung | `quant paper analyze mein` |
| Zeitreise | `quant sim --symbols SPY,EUNL.DE --eur 1000 --from 2020-01-02 --to 2025-12-31` |
| Berichte | `make report-quality`, `make report-baselines`, `make report-ml` (nach `reports/`) |

Hinweise zum Paper-Konto:
- Vor jedem Kauf zeigt das Konto die Kosten und den **Breakeven**: um wie viel Prozent der Kurs steigen muss, damit Kauf- und Verkaufskosten gedeckt sind.
- Live-Kurse sind etwa 15 Minuten verzögert.
- Das Journal liegt in `data/paper/<konto>.jsonl`. Es wird nur ergänzt, nie überschrieben.

### Regeln festlegen statt nachjustieren

```sh
quant rules add lowvol-etf3 --criterion vol_forecast_low --top 3 --rebalance-days 21 --groups us_etf,xetra_etf
quant rules list
quant rules show lowvol-etf3
quant rules forward lowvol-etf3
quant rules bot --all        # läuft auch in `make update`
```

1. **Festlegen:** Die Regel wird gesperrt. Jede Änderung ergibt eine neue Version und zählt als weiterer Versuch.
2. **Rückwärts testen:** Die Regel läuft über die ganze Historie, mit Kosten, Vergleich mit Buy-and-Hold und Korrektur für die Zahl der Versuche. Der Bericht nennt, wie lange ein Vorwärtstest für einen belastbaren Befund dauern müsste.
3. **Vorwärts prüfen:** Der Bot handelt die Regel mechanisch im Konto `bot-<name>-v<n>`. Nur der Zeitraum nach der Festlegung ist ein echter Test.

Leitest du aus dem Journal Regeln ab und passt sie immer wieder an, testest du viele Varianten und behältst die beste. Belastbar wird eine Regel erst, wenn sie vorher festgelegt und danach auf neuen Daten geprüft wurde.

## Was die Auswertungen (nicht) aussagen

- Alle Strategiezahlen verstehen sich **nach Kosten**. Die Kosten stehen in `config/costs.yaml`, es sind Schätzwerte mit Sensitivitätsanalyse.
- **Jede Variante wird gezählt** (`experiments/ledger.jsonl`). Kennzahlen werden mit Deflated Sharpe Ratio und PBO relativiert.
- **Hold-out:** Daten ab `holdout_start` (`config/settings.yaml`) liest keine Forschungsauswertung.
- Einzelaktien sind **survivorship-belastet**, Ergebnisse dort sind systematisch zu optimistisch.
- Eine schriftliche Einordnung kann je Bericht unter `docs/interpretations/<bericht>.md` liegen (erste Zeile `snapshot: <id>`). Ändert sich der Datenstand, versieht der Bericht sie mit einem Warnhinweis.

## Daten

| Ort | Inhalt |
|---|---|
| `data/raw/<quelle>/<symbol>/<zeit>.parquet` | Rohabrufe, unveränderlich (read-only) |
| `data/manifest.jsonl` | je Abruf: Quelle, Zeit, Parameter, SHA-256 |
| `data/processed/` | deterministisch aus Rohdaten gebaut (`make data-offline`), Snapshot-ID in `snapshot.json` |
| `data/paper/` | Paper-Trading-Journale |
| `experiments/` | Versuchszähler, Regel-Register, Sperrdateien (append-only) |

Keiner dieser Ordner liegt im Git.

## Automatisierung (optional)

`ops/systemd/` enthält einen User-Service und einen Timer für `make update`: Datenabruf, Datenstand und Regel-Bots. Der Timer läuft täglich um 07:00, holt verpasste Läufe nach und arbeitet mit niedriger Priorität.

```sh
systemctl --user link "$PWD"/ops/systemd/quant-update.service \
                      "$PWD"/ops/systemd/quant-update.timer
systemctl --user enable --now quant-update.timer
systemctl --user list-timers | grep quant     # Kontrolle
journalctl --user -u quant-update.service     # Logs
```

Deaktivieren: `systemctl --user disable --now quant-update.timer`.

## Struktur

```
config/      universe.yaml, costs.yaml, settings.yaml
src/quant/   data/ features/ models/{vol,ml}/ validation/ backtest/ reporting/
             overview/ paper/ rules/ research/ app/ cli.py
tests/       pytest (inkl. Look-ahead-, Leakage- und Validierungs-Eigentests)
ops/systemd/ Service- und Timer-Unit (optional)
bin/uv       uv-Wrapper mit projektlokalen Caches
```
