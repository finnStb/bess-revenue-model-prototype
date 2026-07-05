# Hot Context

Last updated: 2026-07-05

## Current Focus

**Public GitHub repo + GitHub Pages** for portfolio / internship application.

Core story: LP/MILP dispatch learning experiment — Oracle vs Naive vs exploratory ML (Ridge/HistGBM + Open-Meteo). Honest framing: forecast models are side quest; optimization under assumptions is the point.

## Project Status (what works today)

| Area                                     | Status                                                         |
| ---------------------------------------- | -------------------------------------------------------------- |
| Oracle upper bound                       | ✅ `main.py --mode oracle`                                     |
| Naive forecast backtest                  | ✅ rolling daily, warmup, tests                                |
| Ridge-OM / HistGBM-OM                    | ✅ notebooks + report export                                   |
| SMARD + Open-Meteo download              | ✅                                                             |
| 15-min auto resolution (post 2025-10-01) | ✅                                                             |
| Tests                                    | ✅ ~42 (`pytest tests/ -v`)                                    |
| GitHub Pages (`docs/`)                   | ✅ `export_report_metrics.py` + `build_github_pages_report.py` |
| Case config split                        | ✅ `configs/default.yaml` + `src/case_config.py`               |
| Price-taker disclaimer                   | ✅ README, Pages footer, agent knowledge                       |

## Recently Changed

- Config refactor: YAML = case only; strategy via `case_config` / `--mode`
- GitHub Pages site with strategy explorer, quantile plot, authentic German copy
- Agent docs sync (this pass)

## Before First Public Push (checklist)

1. `git init` — repo not initialized yet
2. `git status`: no `.venv`, no `data/raw/*.csv`, no `results/`, no secrets
3. Decide: commit `orienterung-init/`? (personal notes — **recommend gitignore** for public repo)
4. Run `export_report_metrics.py` + `build_github_pages_report.py` with real `--repo-url`
5. Optional: add `LICENSE` (e.g. MIT)
6. GitHub Pages: Settings → Pages → branch `main`, folder `/docs`

## Active Warnings (always mention in demos)

- Oracle = upper bound, not live revenue
- Naive / ML = causal forecast but still **price-taker**
- SMARD CSV not in git — reviewer runs download scripts
- Open-Meteo needed for ML strategies and full report export
- Do not commit `.env`, raw data, or `results/`

## Open Questions

- Public repo: include `orienterung-init/` or README + Pages only?
- SMARD lookahead notebooks: keep in repo as “experiment archive” (current) or move to branch?
