# Data Sources

What price data this prototype uses and how to load it.

See also: [markets.md](markets.md), [../project_map.md](../project_map.md) (download script).

---

## SMARD Day-Ahead DE-LU (primary)

- **Filter:** 4169 (Day-Ahead auction price)
- **Region:** DE-LU
- **Script:** `scripts/download_smard_day_ahead.py` → writes to `data/raw/`
- **License:** SMARD / Bundesnetzagentur — [CC BY 4.0](https://www.smard.de/)
- **Not in git:** CSV files are gitignored (size); clone repo → run download script

### Download commands

```bash
python scripts/download_smard_day_ahead.py
```

SMARD UI filter IDs differ from API IDs (e.g. UI `1004067` → API `4067`). See script header for mapping.

**Forecast timing:** SMARD Day-Ahead forecasts are typically published ~18:00 D-1 — use as proxy features, not strict causal DA bidding inputs before ~12:00 gate closure.

### Expected CSV columns

**Prices** (`smard_day_ahead_DE-LU_{start}_{end}.csv`):

```text
timestamp, price_eur_per_mwh
```

**Combined bundle** (`smard_data_DE-LU_{start}_{end}.csv`):

```text
timestamp, price_eur_per_mwh,
forecast_wind_offshore_mw, forecast_wind_onshore_mw, forecast_solar_mw,
forecast_load_mw, forecast_residual_load_mw
```

Units: prices in EUR/MWh; forecasts in MW.

**Delivery resolution in CSV:** hourly before delivery day 2025-10-01, 15-min from 2025-10-01 (same rule as `timestep_hours: auto` in configs).

Timestamps are localized to `Europe/Berlin` in `data_loader.py`.

### Config reference

Case YAML (`configs/default.yaml`):

```yaml
simulation:
  data_source: csv
  price_csv: auto   # neueste passende Datei in data/raw/
  timestep_hours: auto
```

Run mode: `python src/main.py --mode oracle|naive` or `src/case_config.py` helpers.

`auto` applies [DE-LU resolution rules](markets.md) (hourly before 2025-10-01 delivery, quarter-hour after).

### Naive mode warmup

`load_prices()` extends `simulation.start` backward via `warmup_load_start()` so forecasts are valid on the first backtest day. See [backtesting_modes.md](backtesting_modes.md).

---

## Synthetic prices

- `data_source: synthetic` in config — generated in `data_loader.generate_synthetic_prices()`
- For model plumbing tests only; not for stakeholder-facing revenue conclusions

---

## Future (not implemented)

- Price forecast model using SMARD forecast features + calendar + past prices
- Intraday / order book data
