# Decisions, Assumptions, Anti-Patterns, Open Questions

This file stores project meaning that is not obvious from code.

Use it for:

- decisions
- trade-offs
- assumptions
- simplifications
- anti-patterns
- open questions
- things future agents should not accidentally undo

Do not use it for tiny implementation details.

## Decisions

### 2026-07-01 — Initial lightweight Agent OS

Decision:
Use a minimal Agent Operating System with one Cursor rule and four memory files.

Reason:

- keeps context overhead low
- gives agents persistent orientation
- avoids building a heavy documentation system
- reduces blind search and duplicate code
- can run for weeks without constant maintenance

Alternatives:

- no memory system
- full wiki with logs/frontmatter
- exhaustive function-level documentation

Trade-off:
This system will not document every detail. It relies on source code for implementation truth and memory files for navigation and rationale.

Revisit when:

- agents repeatedly miss important context
- project structure grows beyond what `project_map.md` can represent
- decisions become too many for this file

---

### 2026-07-01 — Project is evaluation prototype, not live trading bot

Decision:
Treat this as a BESS revenue model / project evaluation prototype, not a live trading system.

Reason:
Target use case is estimating BESS revenue potential from historical prices and scenarios — backtesting, forecasting assumptions, project comparison, stakeholder communication.

Implication:
Do not prioritize live APIs, order execution, latency, exchange connectivity, or real-time monitoring.

---

### 2026-07-01 — Start with standalone Day-Ahead BESS

Decision:
First useful model is standalone Day-Ahead BESS dispatch.

Reason:
Smallest useful core — validates SoC logic, dispatch behavior, revenue calculation, plots.

Later extensions:

- grid limits (partially done: import/export caps)
- co-location + curtailment
- degradation costs
- Intraday approximation
- balancing markets / reserve products
- long-term scenarios

---

### 2026-07-01 — PuLP + CBC as first optimization stack

Decision:
Use PuLP for MILP formulation with CBC as default solver (HiGHS optional).

Reason:

- User already has LP/MILP experience
- PuLP is lightweight and readable for demos
- No heavy modeling framework needed at MVP stage
- CBC ships with PuLP out of the box

Alternatives considered:

- Pyomo (more powerful, heavier)
- SciPy linprog (LP only, no native binary variables)
- HiGHS directly (lower-level, less readable formulation)

Trade-off:
PuLP 4.0 deprecations (`LpVariable.dicts`, `PULP_CBC_CMD`) — acceptable for prototype; revisit if upgrading PuLP major version.

Revisit when:

- model size grows significantly (many scenarios, 15-min resolution over years)
- need for non-linear constraints or advanced solver features

---

### 2026-07-01 — DE-LU Day-Ahead resolution switch on 2025-10-01

Decision:
Use `timestep_hours: auto` for SMARD Day-Ahead: hourly dispatch before 2025-10-01 delivery, 15-min (0.25 h) from 2025-10-01 onward.

Reason:
EPEX/SDAC implemented 15-min MTU in Day-Ahead coupling on trading day 2025-09-30 for delivery 2025-10-01. SMARD quarterhour files before that date repeat the same price across 4 quarter-hour slots within each hour.

Implementation:

- `DE_LU_DAY_AHEAD_QH_DELIVERY_START = 2025-10-01 Europe/Berlin`
- `apply_de_lu_day_ahead_resolution()` resamples pre-cutoff to hourly, keeps post-cutoff at 15-min
- Model uses per-step `dt_hours` array in SoC dynamics and objective

Note:
Do not confuse with Intraday 15-min (earlier) or older EU MTU discussions (2020). This decision is specifically about **Day-Ahead SDAC** go-live Oct 2025.

Post-2025-10-01 quarter-hour sawtooth patterns in raw SMARD data are **market data, not smoothed**. See `knowledge/markets.md`.

---

---

### 2026-07-05 — Case YAML vs. run mode (`case_config`)

Decision:
YAML configs describe **cases** (battery, costs, data window, forecast defaults). Strategy / simulation mode is set in code or CLI (`main.py --mode oracle|naive`), not one YAML per model.

Reason:
Configs were meant for trying different project assumptions (50 vs 100 MWh, fees, dates), not for duplicating the same case across Oracle/Naive/ML entry points.

Files:

- `configs/default.yaml` (single canonical case)
- `src/case_config.py`
- Removed: `configs/oracle_upper_bound.yaml`, `configs/naive_forecast_backtest.yaml`

---

### 2026-07-01 — Oracle Upper Bound as explicit simulation mode

Decision:
Label current perfect-foresight optimization as `oracle_upper_bound`, not generic `backtest`.

Reason:
Historical SMARD Day-Ahead prices are realized clearing prices. Optimizing on them as if known before gate closure is an **upper bound** for technical arbitrage potential — useful but not achievable live.

Key distinction:

```text
Oracle Revenue    = max potential with perfect foresight (current code)
Realistic Revenue = forecast → optimize → settle on actual (`naive_forecast_backtest` implemented)
```

Config fields (set in code via `case_config`, not in case YAML):

- `simulation.mode: oracle_upper_bound`
- `price_input: historical_day_ahead_smard`
- `decision_timing: ex_post`

Files:

- `configs/default.yaml` (case)
- `src/case_config.py`
- `notebooks/exploration_oracle_upper_bound.py`

Do not present oracle results as expected project revenue.

Next (not implemented): richer forecasts, bid/auction layer, intraday.

See `knowledge/backtesting_modes.md`.

---

### 2026-07-03 — Naive forecast backtest (`naive_forecast_backtest`)

Decision:
First causal backtest: optimize on naive forecast, settle on actual SMARD DA prices.

Forecast: same clock-time mean over `[auction - 72h, auction)`; default auction D-1 12:00 Berlin.

Execution: rolling daily MILP, SoC carry-over, `warmup_load_start()` for history before backtest start.

Files: `src/forecast.py`, `src/naive_backtest.py`, `configs/default.yaml`, `src/case_config.py`, `tests/test_forecast.py`.

---

### 2026-07-03 — Price-taker / perfect DA clearing (all modes)

Decision:
Optimized MW per slot always clear at DA clearing price. No bid curves. Document in README and configs.

See `knowledge/backtesting_modes.md`.

---

### 2026-07-01 — Architecture: separate price_actual vs price_forecast

Decision:
Backtest modes separate `price_actual`, `price_forecast`, and decision timing.

Status: implemented in naive mode; oracle uses same prices for optimize and settle (lookahead).

Flow (naive):

```text
forecast at D-1 gate -> optimize -> settle with actual DA prices
```

---

### 2026-07-01 — No smoothing of post-cutoff 15-min Day-Ahead prices

Decision:
Do not smooth, average, or interpolate 15-min Day-Ahead prices after 2025-10-01.

Reason:
Each price is the clearing result for one 15-min delivery interval from a single day-ahead auction. Smoothing would hide real intra-hour arbitrage opportunities relevant for BESS.

Implication:
If zigzag/sawtooth appears in raw SMARD data, treat as real unless data-pipeline checks fail (see `knowledge/markets.md`).

---

### 2026-07-01 — Perfect foresight (oracle mode only)

Decision:
Perfect foresight applies only to `oracle_upper_bound` mode.

Reason:
Upper bound benchmark. Realistic modes must use forecasts available at decision time.

Implication:
Do not present oracle backtest results as achievable real-time performance.

---

### 2026-07-01 — Separate charge/discharge efficiency

Decision:
Model `efficiency_charge` and `efficiency_discharge` separately (both default 0.96 in config).

Reason:
More realistic than single round-trip efficiency; common in BESS modeling.

SoC dynamics:
`soc[t+1] = soc[t] + dt * η_charge * charge - dt * discharge / η_discharge`

---

### 2026-07-01 — MILP for no simultaneous charge/discharge

Decision:
Use binary variable `is_charging[t]` to prevent simultaneous charge and discharge.

Reason:
Physically realistic; standard approach for BESS dispatch MILP.

Alternative:
Single net power variable with absolute value (LP but less explicit).

---

### 2026-07-01 — SMARD as primary Day-Ahead data source (DE-LU)

Decision:
Use SMARD (Bundesnetzagentur) API filter 4169 for Day-Ahead wholesale prices, region DE-LU.

Reason:

- Free, CC BY 4.0, no API token
- Direct German market data
- Native `hour` and `quarterhour` resolutions

Implementation:

- `scripts/download_smard_day_ahead.py`
- Stored in `data/raw/smard_day_ahead_DE-LU_{resolution}_{start}_{end}.csv`
- Timestamps in Europe/Berlin

Alternatives not chosen first:

- ENTSO-E Transparency Platform (token required, more friction)
- Manual SMARD download center (max 2 years per file, not scriptable)

Trade-off:
API returns weekly chunks (~340 requests for 2020–today); null values at tail must be skipped.

---

### 2026-07-01 — Flat module structure in `src/`

Decision:
Flat `src/` with single-responsibility files — no package hierarchy, no Clean Architecture layers.

Reason:
Matches 80/20 philosophy from project brief. Readable for non-senior-architect audience (Telis internship context).

Do not introduce subpackages unless a module clearly outgrows its file.

---

## Active Assumptions

- Code is the source of truth for implementation details.
- Project memory is for orientation, responsibilities, assumptions, and rationale.
- Memory should save context, not create bureaucracy.
- Only semantically important changes should update memory.
- Perfect foresight for backtesting unless stated otherwise.
- Price-taker behavior (no market impact).
- Post-2025-10-01: 15-min prices used as-is (`dt=0.25`), no smoothing — sawtooth may be real market structure
- Pre-2025-10-01: hourly equivalence (SMARD QH slots often identical within hour)
- Negative prices are allowed (no artificial floor in optimizer; synthetic data clipped at 5 EUR/MWh).
- Trading costs are a flat EUR/MWh fee on all import + export energy.
- End SoC is currently free (no cyclic constraint) — short backtests may end at any SoC within bounds.
- Grid export = discharge, grid import = charge (standalone, no separate grid charging semantics yet).
- Synthetic prices use seeded RNG (seed=42) for reproducibility.
- Intraday not yet modeled.
- Co-location not yet modeled.
- Degradation not yet in objective.

---

## Modeling Anti-Patterns

### Do not smooth post-2025-10-01 Day-Ahead prices

Bad:

- averaging 4 quarter-hours to one hourly price for backtests after SDAC 15-min go-live
- interpolating between hourly and quarter-hour series

Better:

- use native 15-min prices with `dt_hours=0.25`
- treat intra-hour sawtooth as market data if present in raw SMARD

### Do not pretend false realism

Bad:

- hardcoding random fees as if they were exact
- modeling Intraday as exact without real data
- ignoring uncertainty but presenting results as forecasts
- using synthetic prices in stakeholder-facing conclusions

Better:

- document simplifications in `decisions.md`
- make assumptions configurable in YAML
- use sensitivity analysis

### Do not hide modeling assumptions in code

If an assumption materially changes revenue, document it here.

Examples:

- price-taker assumption
- perfect foresight
- end SoC convention
- degradation cost per MWh throughput
- grid charging allowed or forbidden
- co-location export limit

### Do not over-structure early

Prefer simple files and clear responsibilities.
Only introduce folders, abstractions, or workflows when the project actually needs them.

### Do not mirror the codebase in markdown

Bad:

- listing every function
- listing every object
- duplicating implementation details

Better:

- describe module responsibilities in `project_map.md`
- document architecture boundaries
- document why important choices were made

### Do not create parallel implementations

Before adding a new module, class, or utility, check whether similar functionality already exists in `src/`.

Extend or refactor instead of duplicating.

---

## SMARD “Day-Ahead” system forecasts — not a 12:00 bidding input (2026-07)

**Context:** Ridge and HistGBM price models use SMARD combined CSV (DA prices + ÜNB system forecasts).

### What SMARD “Day-Ahead forecasts” actually are

They are **transparency / system forecasts for the delivery day**, published **after** the Day-Ahead auction — useful for analysis, Intraday, system operation, forecast-vs-actual comparison, and public transparency. The label “Day-Ahead” means **forecast for the next delivery day**, not necessarily **available before the DA auction**.

### Timeline (same delivery day D)

```text
12:00 D-1  → Day-Ahead orders must be submitted (EPEX gate closure)
~12:45     → DA auction result / clearing prices
18:00 D-1  → SMARD ÜNB forecasts for wind/PV/load etc. for delivery day D
08:00 D    → further forecast update (SMARD: at least one update by morning)
```

**Conclusion:** 18:00 is **too late** for strict same-day DA bidding at 12:00.

**Sources:**

- EPEX Day-Ahead basics (orders before 12:00 CET): https://www.epexspot.com/en/basicspowermarket
- SMARD wiki “Forecast data” (ÜNB data ~18:00 for next day): https://www.smard.de/page/en/wiki-article/5884/206318
- SMARD Intraday generation forecasts (DA vs ID comparison): https://www.smard.de/en/new-on-smard-intraday-generation-forecasts-210554

### What these forecasts are for (not primarily 12:00 DA bids)

1. **Transparency** — public view of expected generation/load
2. **Intraday trading** — post-DA position adjustment as weather/system evolves
3. **System operation / balancing** — TSO schedules, redispatch, balancing
4. **Forecast error analysis** — compare prognosis vs realized generation
5. **Research reference data** — still valuable for price/ID/system studies

### What this means for Ridge / HistGBM models

| Feature group                     | Strictly causal for D-1 12:00? | Mode                           |
| --------------------------------- | ------------------------------ | ------------------------------ |
| Calendar (slot, weekday, holiday) | Yes                            | causal                         |
| Price lags, rolling, 30d SMA      | Yes (`delivery < auction`)     | causal                         |
| SMARD wind/PV/load/residual load  | **No**                         | `public_system_forecast_proxy` |

We use SMARD forecasts as an **explicit lookahead experiment**: explore how much signal public system forecasts could add to optimization **if** such data were available at bid time. This is **not** achievable live performance for the 12:00 DA gate — cleaner than pretending 18:00 SMARD data were real bidding inputs.

**Constant in code:** `SMARD_FORECAST_INPUT_MODE = "public_system_forecast_proxy"` in `price_forecast_features.py`.

**Dispatch backtests** (Teil 2 notebooks): optimize on model forecast, settle on actual DA prices — price-taker. ML forecast inherits the same SMARD lookahead on system forecasts; price-lag features remain causal.

**Future:** strict 12:00-causal inputs would need earlier forecasts (e.g. weather/provider, ENTSO-E, or SMARD Intraday series for ID phase — different product).

---

## Open-Meteo previous_day2 weather index (causal weather experiment, 2026-07)

**Context:** SMARD system forecasts are lookahead for 12:00 DA. Open-Meteo **Previous Runs** (`previous_day2` = 48 h before valid time) are a causal weather proxy from **March 2024** archive onward.

**Design:**

- 10 anchor points (5 PV-weighted south/east, 5 wind-weighted north/coast) — capacity proxies, not a full raster
- Variables: `shortwave_radiation_previous_day2`, `wind_speed_100m_previous_day2`
- National indices: `pv_ghi_idx`, `wind_speed_idx`, `wind_power_proxy_idx` (capacity-weighted v³ for wind **power** correlation — SMARD wind is MW not m/s)

**Not in price model yet** (step 5 deferred): validate vs SMARD **actual** generation first.

**Implementation:** `src/open_meteo_de_weather_index.py`, `src/smard_generation.py`, `scripts/download_open_meteo_previous_runs.py`, `scripts/download_smard_actual_generation.py`, `notebooks/exploration_open_meteo_smard_correlation.py`.

**Default download start:** `2024-03-01` (`DEFAULT_START_DATE`).

**Price model (step 5):** `src/price_forecast_features_open_meteo.py`, `run_histgbm_open_meteo_price_forecast_backtest` in `price_forecast_gbm.py`, notebook `exploration_histgbm_open_meteo_price_forecast_backtest.py`. Features: calendar + price lags + `pv_ghi_idx`, `wind_onshore_speed_idx`, `wind_offshore_speed_idx`. First test month default `2024-04`.

---

## Ridge price forecast (first ML model, 2026-07)

**Context:** SMARD combined data (DA price + system forecasts) available. Plan: Ridge → GBM → optional MLP.

**Model choice — Ridge first:**

- Interpretable coefficients for portfolio / stakeholder demos
- Strong baseline with ~18 tabular features and ~50k hourly rows
- L2 regularization handles correlated SMARD forecasts + price lags
- Fast monthly walk-forward folds — validate feature design before GBM/MLP

**Features:**

- **Causal (D-1 12:00):** calendar; price lags 1d/2d/7d (same slot), rolling mean/std 7d; `price_sma_30d_global`
- **Lookahead experiment:** SMARD forecasts only (PV, wind on/offshore, load, residual load) — see SMARD forecast timing section above

**Resolution:** Linear backtest on **hourly regime only** (delivery before 2025-10-01). Do not mix hourly and 15-min in one Ridge model — different slot geometry. Quarter-hour backtest = separate phase.

**Train/test:** Expanding window, monthly folds. Train: `auction_ts < test_month_start`. Test: delivery slots in test month. Strict non-overlap on **price-derived** features.

**SMARD system forecasts:** `public_system_forecast_proxy` — documented lookahead; not a 12:00 bidding input (see section above).

**Implementation:** `src/price_forecast_features.py`, `src/price_forecast_ridge.py`, `notebooks/exploration_ridge_smard_forecast_lookahead_backtest.py`, `notebooks/exploration_ridge_open_meteo_price_forecast_backtest.py`, `tests/test_price_forecast_ridge.py`.

**Not yet:** ElasticNet, LightGBM/XGBoost, MLP; 15-min-era backtest.

---

## HistGradientBoosting price forecast (model 2, 2026-07)

**Context:** Ridge walk-forward validated feature design. Next step: nonlinear model on **same causal features**.

**Model choice — `HistGradientBoostingRegressor` (sklearn):**

- No extra dependency (XGBoost/LightGBM deferred until HistGBM limits are clear)
- Tabular ~18 features — trees capture interactions (e.g. PV × residual load) without manual crosses
- No `StandardScaler` (unlike Ridge)
- Regularization: `max_depth=8`, `min_samples_leaf=30`, `l2_regularization=1.0`, **early stopping** on last 10% of chronologically sorted training rows per fold
- Fixed hyperparameters per fold (no grid search) — prototype speed and less overfit to each test month
- Interpretability via permutation importance on last fold (HistGBM has no `feature_importances_`)

**Why not RandomForest:** no native early stopping → higher overfit risk on hourly price noise.

**Why not LightGBM/XGBoost yet:** portfolio prototype; fair Ridge vs HistGBM comparison on identical pipeline first.

**Shared infrastructure:** `src/price_forecast_walkforward.py` (monthly expanding-window folds, metrics).

**Implementation:** `src/price_forecast_gbm.py`, `notebooks/exploration_histgbm_smard_forecast_lookahead_backtest.py`, `notebooks/exploration_histgbm_open_meteo_price_forecast_backtest.py`, `tests/test_price_forecast_gbm.py`.

**Same as Ridge:** hourly regime only; causal price/calendar features; SMARD forecast lookahead experiment; dispatch via `run_forecast_dispatch_backtest`.

**Not yet:** hyperparameter search, LightGBM, MLP, 15-min-era backtest.

---

## Open Questions

- Richer forecast features from SMARD (wind/PV/load) — which series are downloadable?
- How to approximate Intraday without high-quality free historical data?
- When to add co-location — before or after Intraday?
- Bid/auction layer: worth a simplified clearing model for portfolio v2?

---

## Revisit Triggers

Review this file when:

- the project changes direction
- a major new module is added
- a new market is modeled
- a new data source is introduced
- an important assumption breaks
- the same bug/pattern appears repeatedly
- agents keep making the same wrong kind of change
