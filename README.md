# BESS Revenue Model — Prototyp

Parametrisierbares **Bewertungs- und Dispatch-Modell** für Batteriespeicher (BESS) am deutschen Day-Ahead-Markt (DE-LU).

**Fragestellung:** _Was hätte ein Speicher mit diesen Parametern historisch verdient — und wie weit ist das von einem realistischen Szenario entfernt?_

Kein Live-Trading, sondern reproduzierbares Backtesting mit klar dokumentierten Annahmen.

---

## Highlights (Code Sample)

- **Kern liegt in den Exploration-Notebooks:** `.py`-Dateien mit `# %%`-Zellen, die verschiedene Methoden zur MILP-Dispatch-Optimierung durchprobieren und die Ergebnisse direkt visualisieren (siehe [Notebooks](#exploration-notebooks-kern-des-projekts))
- **MILP-Dispatch** (PuLP/CBC): SoC, Wirkungsgrad, keine gleichzeitige Ladung/Entladung
- **Zwei Backtest-Modi:** Oracle (obere Schranke) vs. Naive Forecast (kausal), plus explorative ML-Forecasts (Ridge / HistGBM + Open-Meteo)
- **SMARD Day-Ahead** Download + automatische Auflösung (stündlich / 15-min ab Okt 2025)
- **Config-driven** (YAML cases + CLI mode), **~42 Tests**, Plotly-Visualisierung
- **AI Agent OS:** [AGENTS.md](AGENTS.md) — wie das Repo mit Cursor Rules + `agent_memory/` strukturiert ist

---

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Daten laden (einmalig)

SMARD-CSV ist nicht im Repo (zu groß). Nach dem Klonen:

```bash
python scripts/download_smard_day_ahead.py
```

Lizenz: [SMARD](https://www.smard.de/) — CC BY 4.0.

Für ML-Strategien und den GitHub-Pages-Report zusätzlich:

```bash
python scripts/download_open_meteo_previous_runs.py
```

Open-Meteo: [CC BY 4.0](https://open-meteo.com/).

## Starten

**Empfohlener Einstieg:** die [Exploration-Notebooks](#exploration-notebooks-kern-des-projekts)
Zelle für Zelle im Jupyter-Plugin ausführen — dort liegt die eigentliche Analyse und Visualisierung.

Für einen schnellen einzelnen Lauf über die CLI:

```bash
pytest tests/ -v

# Anlagefall in configs/default.yaml — Laufmodus per Flag
python src/main.py --mode oracle
python src/main.py --mode naive

# anderer Fall (z.B. kopiertes YAML)
python src/main.py --config configs/mein_fall.yaml --mode naive
```

Ergebnisse: `results/` (`summary.csv`, `dispatch_timeseries.csv`, `dispatch_plot.html`).

## Config vs. Laufmodus

| Was                   | Wo                         | Beispiel                                                         |
| --------------------- | -------------------------- | ---------------------------------------------------------------- |
| **Anlagefall**        | YAML in `configs/`         | 50 MW / 100 MWh, Kosten, Datenfenster, Forecast-Defaults         |
| **Strategie / Modus** | Code oder `main.py --mode` | `oracle` (Perfect Foresight) vs. `naive` (rollierender Forecast) |

Neuen Fall testen: `default.yaml` kopieren und Battery/Kosten/Fenster anpassen — nicht pro Modell eine eigene Datei.

| Modus    | CLI             | Bedeutung                                                         |
| -------- | --------------- | ----------------------------------------------------------------- |
| `oracle` | `--mode oracle` | Perfect Foresight auf historische DA-Preise → obere Schranke      |
| `naive`  | `--mode naive`  | Slot-Mittel-Prognose (72h), rollierend täglich → kausale Baseline |

**Gemeinsame Annahme:** Price-Taker — alle optimierten MW werden zum DA-Clearingpreis abgerechnet (keine Gebotskurve). Details: `agent_memory/knowledge/backtesting_modes.md`.

## Exploration-Notebooks (Kern des Projekts)

Die eigentliche Arbeit passiert hier: Nach dem Daten-Download probieren diese Notebooks
verschiedene Methoden zur MILP-Dispatch-Optimierung durch (Oracle, Naive, ML-Forecasts) und
stellen die Ergebnisse direkt visuell dar (Plotly). `src/` liefert die wiederverwendbaren
Bausteine (Modell, Datenlader, Ökonomie), die Notebooks kombinieren sie und erzählen die Analyse.

**Ausführung:** Es sind `.py`-Dateien mit `# %%`-Zellen. In der IDE (VS Code / Cursor) werden sie
über das **Jupyter-Plugin** Zelle für Zelle wie ein Notebook ausgeführt — kein `.ipynb` nötig, dafür saubere Diffs in Git und gut mit KI-Agenten zu bearbeiten.

| Datei                                                                 | Inhalt                            |
| --------------------------------------------------------------------- | --------------------------------- |
| `notebooks/exploration_oracle_upper_bound.py`                         | Oracle-Dispatch (obere Schranke)  |
| `notebooks/exploration_naive_forecast_backtest.py`                    | Naive Backtest + Spread-Analyse   |
| `notebooks/exploration_ridge_open_meteo_price_forecast_backtest.py`   | Ridge + Open-Meteo (kausal)       |
| `notebooks/exploration_histgbm_open_meteo_price_forecast_backtest.py` | HistGBM + Open-Meteo              |
| `notebooks/smard_data_explore.py`                                     | SMARD Preise + Forecasts erkunden |

SMARD-Lookahead-Notebooks (`*_smard_forecast_lookahead_*`) sind bewusst **nicht** im Hauptvergleich (Lookahead-Bias).

> `src/main.py` ist der schlanke CLI-Einstieg für einen einzelnen Lauf/Modus. Für Vergleich,
> Analyse und Visualisierung sind die Notebooks gedacht.

## GitHub Pages (Ergebnisstory)

Nach Daten-Download:

```bash
python scripts/export_report_metrics.py
python scripts/build_github_pages_report.py
```

Dann: GitHub → Settings → Pages → Deploy from branch `main`, folder `/docs`.

Die Seite in `docs/index.html` ist die öffentliche Demo (KPIs, Strategie-Explorer, Plotly-Charts).

## Projektstruktur

```text
configs/              Anlagefälle (YAML): Battery, Kosten, Fenster
scripts/              Daten-Download, Report-Export, Pages-Build
src/                  Pipeline (case_config, data_loader, model, report_*, …)
tests/                pytest
notebooks/            Exploration (# %%)
docs/                 GitHub Pages (index.html, report_metrics.json)
agent_memory/         Architektur- & Modus-Doku (für Agenten; siehe AGENTS.md)
data/raw/             Preis-CSVs (gitignored)
results/              Ausgaben von main.py (gitignored)
```

## Modell (Kurz)

- Standalone-BESS, Day-Ahead-Arbitrage
- SoC-Dynamik, Import/Export-Limits, Handels- & Degradationskosten
- Naive Prognose: Mittel gleicher Uhrzeit in 72h vor D-1 12:00

## Geplante Erweiterungen

Co-Location (PV/Wind), bessere Forecasts (SMARD-Fundamentaldaten), Intraday, Regelleistung

---

## Lizenz

**Projektcode** (dieses Repository): [MIT License](LICENSE).

**Externe Daten** (nicht im Repo, nach Download lokal):

| Quelle | Lizenz | Hinweis |
| ------ | ------ | ------- |
| [SMARD](https://www.smard.de/) Day-Ahead-Preise | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Bundesnetzagentur / SMARD.de |
| [Open-Meteo](https://open-meteo.com/) Previous Runs | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Historische Wetter-Forecasts für ML-Strategien |

Die GitHub-Pages-Demo und alle Plots/Kennzahlen sind eigene Berechnungen auf Basis dieser Daten — kein offizielles Ergebnis der Datenanbieter.
