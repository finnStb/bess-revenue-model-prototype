# Project Map

Maps responsibilities — not a full code listing. Update when structure changes.

## Project Goal

Lightweight Python prototype for **BESS Day-Ahead revenue backtesting**: MILP dispatch, economics, Plotly outputs. Evaluation tool, not live trading.

Public demo: **GitHub Pages** story in `docs/` (built from `report_metrics.json` + live dispatch charts).

## Top-Level Structure

```text
bess-revenue-model-prototype/
  .cursor/rules/00-agent-os.mdc     # Agent workflow (optional for reviewers)
  agent_memory/                     # Agent orientation (English)
  orienterung-init/                 # Human notes (German) — optional, consider gitignoring for public repo
  configs/
    default.yaml                    # Case: battery, costs, window, forecast defaults (no strategy mode)
  data/raw/                         # SMARD CSV (gitignored; .gitkeep only)
  docs/                             # GitHub Pages: index.html, css/, data/report_metrics.json
  scripts/
    download_smard_day_ahead.py
    download_open_meteo_previous_runs.py
    export_report_metrics.py        # Strategy comparison → JSON
    build_github_pages_report.py    # JSON + live charts → docs/index.html
  notebooks/
    exploration_oracle_upper_bound.py
    exploration_naive_forecast_backtest.py
    exploration_ridge_open_meteo_price_forecast_backtest.py
    exploration_histgbm_open_meteo_price_forecast_backtest.py
    exploration_ridge_smard_forecast_lookahead_backtest.py   # lookahead experiment (not main report)
    exploration_histgbm_smard_forecast_lookahead_backtest.py
    smard_data_explore.py
  src/
    case_config.py                  # Case YAML + run mode (oracle / naive / forecast dispatch)
    data_loader.py                  # Config load, prices, warmup for naive mode
    forecast.py                     # Naive slot-mean forecast
    naive_backtest.py               # Rolling daily MILP backtest
    model.py / solver.py / economics.py / plots.py
    price_forecast_features.py      # Causal ML features (SMARD)
    price_forecast_features_open_meteo.py
    price_forecast_ridge.py / price_forecast_gbm.py
    open_meteo_de_weather_index.py
    forecast_evaluation.py          # FIFO spreads, arbitrage plots
    report_metrics.py               # 4-strategy comparison export
    report_dispatch.py              # Per-strategy dispatch bundles for Pages explorer
    report_pages.py                 # HTML + Plotly fragments
    main.py                         # CLI: --config (case) + --mode oracle|naive
    scenarios.py                    # Long-term stubs (future)
  tests/                            # pytest (~40+ tests)
  results/                          # gitignored outputs from main.py
  requirements.txt
  README.md
  AGENTS.md
```

## Config vs. Run Mode

| Layer | Where | Example |
| ----- | ----- | ------- |
| **Case** (battery, costs, dates) | `configs/*.yaml` | `default.yaml` — 50 MW / 100 MWh |
| **Strategy / mode** | Code or CLI | `main.py --mode oracle`, `case_config.with_oracle_upper_bound()` |

Do **not** create one YAML per model. Copy `default.yaml` to try another case.

Internal `simulation.mode` values (set in code, not in case YAML):

| Mode | Entry | Purpose |
| ---- | ----- | ------- |
| `oracle_upper_bound` | `main.py --mode oracle` | Upper bound, perfect foresight |
| `naive_forecast_backtest` | `main.py --mode naive` | Forecast optimize, actual settle |

See `knowledge/backtesting_modes.md` for assumptions (especially **price-taker**).

## Module Responsibilities

### `src/case_config.py`

- `load_case_config()`, `with_oracle_upper_bound()`, `with_naive_forecast_backtest()`
- `config_oracle_for_window()`, `config_naive_for_window()`, `config_forecast_dispatch_for_window()`
- Used by `main.py`, `report_metrics.py`, `report_dispatch.py`, notebooks

### `src/data_loader.py`

- Dataclasses: `BatteryConfig`, `ForecastConfig`, `SimulationConfig`, `ProjectConfig`, …
- `load_config()` — YAML case only; `mode` optional in YAML
- `load_prices()` — auto warmup history for naive mode

### `src/report_metrics.py` + `report_pages.py`

- Four strategies: Oracle, Naive, Ridge-OM, HistGBM-OM (Aug–Sep 2025 default window)
- Export JSON for GitHub Pages; build interactive HTML report

### `src/naive_backtest.py`

- `run_naive_forecast_backtest()`, `run_forecast_dispatch_backtest()` — daily rolling MILP

## Architecture Boundaries

- Forecast logic ≠ optimization ≠ settlement
- `price_actual` (SMARD) vs `price_forecast` separated in causal modes
- No bid/auction simulation — price-taker at clearing price (documented)
- Case parameters in YAML; strategy choice in `case_config` / CLI

## Common Commands

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_smard_day_ahead.py
python scripts/download_open_meteo_previous_runs.py   # for ML / report export
pytest tests/ -v
python src/main.py --mode oracle
python src/main.py --mode naive
python scripts/export_report_metrics.py
python scripts/build_github_pages_report.py --repo-url https://github.com/USER/REPO
```

## Validation

After changes: `pytest tests/ -v` + short notebook or main run on 1-week window.
