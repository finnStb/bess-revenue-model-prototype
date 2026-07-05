# %% [markdown]
# # HistGBM Day-Ahead-Preisprognose — Open-Meteo previous_day2 (kausal)
#
# Wie `exploration_histgbm_smard_forecast_lookahead_backtest.py`, aber **ohne SMARD-ÜNB-Forecasts**
# (die erst ~18:00 D-1 kommen = Lookahead).
#
# Stattdessen Wetter aus **Open-Meteo Previous Runs** (`previous_day2` = 48 h vor Lieferzeit):
#
# | Feature | Quelle |
# |---|---|
# | Kalender + Preis-Lags | kausal (D-1 12:00) |
# | `pv_ghi_idx` | Open-Meteo GHI, gewichtet Süd/Ost |
# | `wind_onshore_speed_idx` | Husum/Emden/Rostock (linear m/s) |
# | `wind_offshore_speed_idx` | Helgoland/Cuxhaven (linear m/s) |
#
# **Kein** Last-/Residuallast-Proxy (dafür gibt es hier keine kausale Quelle).
#
# Daten: Open-Meteo-Archiv ab **2024-03-01**. Backtest hier nur **Aug–Sep 2025** (2 Folds) —
# davor ~17 Monate Wetter+Preis-Historie fürs Training.
#
# Vorher:
# ```text
# python scripts/download_open_meteo_previous_runs.py
# python scripts/download_smard_day_ahead.py   # nur Preise nötig
# ```

# %%
from pathlib import Path
import sys

from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from case_config import config_forecast_dispatch_for_window
from data_loader import BERLIN, DE_LU_DAY_AHEAD_QH_DELIVERY_START, PriceSeries  # noqa: E402
from forecast_evaluation import (  # noqa: E402
    arbitrage_pair_stats,
    fifo_import_export_pairs,
    make_arbitrage_joint_figure,
    make_forecast_error_diag_figure,
    make_forecast_vs_actual_figure,
    make_spread_distribution_figure,
    make_timing_quality_figure,
)
from naive_backtest import run_forecast_dispatch_backtest  # noqa: E402
from open_meteo_de_weather_index import DEFAULT_START_DATE, load_de_weather_index  # noqa: E402
from plots import create_dispatch_plot  # noqa: E402
from price_forecast_features import load_smard_combined_dataframe, slice_hourly_regime  # noqa: E402
from price_forecast_features_open_meteo import (  # noqa: E402
    OPEN_METEO_FEATURE_COLUMNS,
    OPEN_METEO_WEATHER_COLUMNS,
    OPEN_METEO_WEATHER_INPUT_MODE,
)
from price_forecast_gbm import (  # noqa: E402
    HistGbmPriceForecastBacktestConfig,
    backtest_summary_table,
    run_histgbm_open_meteo_price_forecast_backtest,
)

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

ACTUAL_COLOR = "#2563eb"
FORECAST_COLOR = "#0f766e"
ERROR_COLOR = "#7c3aed"
CHARGE_COLOR = "#f59e0b"
DISCHARGE_COLOR = "#2563eb"
EPS_MW = 0.01

DISPATCH_START = "2025-08-01"
DISPATCH_END = "2025-09-30"
CASE_CONFIG_PATH = ROOT / "configs" / "default.yaml"

# %% [markdown]
# ## Einstellungen

# %%
MIN_TRAIN_ROWS = 3_000
FIRST_TEST_MONTH = "2025-08"
LAST_TEST_MONTH = "2025-09"

print(f"Backtest-Fenster: {FIRST_TEST_MONTH} – {LAST_TEST_MONTH} (2 monatliche Folds)")
print(f"Training davor: Wetter ab {DEFAULT_START_DATE}, Preis-Historie länger")

# %%
hourly_df = slice_hourly_regime(load_smard_combined_dataframe(ROOT / "data"))
weather_df = load_de_weather_index(ROOT / "data")

print(f"SMARD Preise (stündlich): {hourly_df.index.min().date()} -> {hourly_df.index.max().date()} ({len(hourly_df):,})")
print(f"Open-Meteo Index:         {weather_df.index.min()} -> {weather_df.index.max()} ({len(weather_df):,})")
overlap = hourly_df.index.intersection(weather_df.index)
print(f"Überlappung Preis+Wetter: {len(overlap):,} Stunden")
print(f"Wetter-Modus: {OPEN_METEO_WEATHER_INPUT_MODE} (previous_day2, ab {DEFAULT_START_DATE})")
print(f"Wetter-Features: {OPEN_METEO_WEATHER_COLUMNS}")

config = HistGbmPriceForecastBacktestConfig(
    first_test_month=FIRST_TEST_MONTH,
    last_test_month=LAST_TEST_MONTH,
    min_train_rows=MIN_TRAIN_ROWS,
    resolution_regime="hourly",
)

# %% [markdown]
# ## Backtest laufen lassen

# %%
result = run_histgbm_open_meteo_price_forecast_backtest(hourly_df, weather_df, config)
summary = backtest_summary_table(result)

forecast = result.forecasts
actual = result.actuals
error = forecast - actual

print(f"Test-Folds: {len(result.fold_results)}")
print(f"Gesamt MAE:  {result.overall_mae:.2f} EUR/MWh")
print(f"Gesamt RMSE: {result.overall_rmse:.2f} EUR/MWh")
print(f"Test-Slots:  {len(forecast):,}")
print(f"Ø Early-Stopping-Iterationen: {summary['n_iter'].mean():.0f}")
print("\nFold-Übersicht (erste/letzte Zeilen):")
print(summary.head(3).to_string(index=False))
print("...")
print(summary.tail(3).to_string(index=False))

# %% [markdown]
# ## Prognose vs. realisierter Preis (Stichprobe)

# %%
sample_start = pd.Timestamp("2025-09-01", tz=BERLIN)
sample_end = pd.Timestamp("2025-09-14", tz=BERLIN)
mask = (forecast.index >= sample_start) & (forecast.index <= sample_end)
f_s = forecast.loc[mask]
a_s = actual.loc[mask]

fig_prices = go.Figure()
fig_prices.add_trace(
    go.Scatter(x=a_s.index, y=a_s.values, name="Tatsächlich", line=dict(color=ACTUAL_COLOR, width=2))
)
fig_prices.add_trace(
    go.Scatter(
        x=f_s.index,
        y=f_s.values,
        name="HistGBM (Open-Meteo)",
        line=dict(color=FORECAST_COLOR, width=2),
    )
)
fig_prices.update_layout(
    title="HistGBM + Open-Meteo vs. realisierter DA-Preis — Stichprobe Sep 2025",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=450,
)
fig_prices.show()

# %% [markdown]
# ## Fehlerverteilung & Monats-MAE

# %%
fig_err = make_subplots(rows=1, cols=2, subplot_titles=("Fehlerverteilung", "MAE je Testmonat"))
fig_err.add_trace(go.Histogram(x=error.values, nbinsx=80, marker_color=ERROR_COLOR), row=1, col=1)
fig_err.add_trace(
    go.Bar(x=summary["test_month"], y=summary["mae"], marker_color=FORECAST_COLOR),
    row=1,
    col=2,
)
fig_err.update_xaxes(title_text="EUR/MWh", row=1, col=1)
fig_err.update_yaxes(title_text="Anzahl", row=1, col=1)
fig_err.update_yaxes(title_text="MAE", row=1, col=2)
fig_err.update_layout(
    title="HistGBM Open-Meteo Backtest — Fehler",
    template="plotly_white",
    height=420,
    showlegend=False,
)
fig_err.update_xaxes(tickangle=-45, row=1, col=2)
fig_err.show()

# %% [markdown]
# ## Scatter: Prognose vs. Ist

# %%
sample_n = min(15_000, len(forecast))
step = max(1, len(forecast) // sample_n)
sc = pd.DataFrame({"actual": actual.iloc[::step], "forecast": forecast.iloc[::step]})

fig_sc = go.Figure()
fig_sc.add_trace(
    go.Scatter(
        x=sc["actual"],
        y=sc["forecast"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=FORECAST_COLOR),
    )
)
lo, hi = sc["actual"].min(), sc["actual"].max()
fig_sc.add_trace(
    go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="y=x")
)
fig_sc.update_layout(
    title="HistGBM Open-Meteo: Prognose vs. Ist",
    xaxis_title="Tatsächlich EUR/MWh",
    yaxis_title="Prognose EUR/MWh",
    template="plotly_white",
    height=450,
)
fig_sc.show()

# %% [markdown]
# ## Permutation Importance (letzter Fold)

# %%
last_month = result.fold_results[-1].test_month
imp_sorted = result.last_fold_permutation_importance.sort_values(ascending=True)

fig_imp = go.Figure(
    go.Bar(
        x=imp_sorted.values,
        y=imp_sorted.index,
        orientation="h",
        marker_color=FORECAST_COLOR,
    )
)
fig_imp.update_layout(
    title=f"Permutation Importance — Fold {last_month} ({len(OPEN_METEO_FEATURE_COLUMNS)} Features)",
    xaxis_title="Δ MAE (Permutation)",
    template="plotly_white",
    height=520,
)
fig_imp.show()

# %% [markdown]
# ## Baseline: SMA 30d vs. HistGBM

# %%
baseline = result.feature_frame.loc[forecast.index, "price_sma_30d_global"]
base_err = baseline - actual
print(f"Baseline SMA-30d global  MAE: {base_err.abs().mean():.2f} EUR/MWh")
print(f"HistGBM Open-Meteo       MAE: {result.overall_mae:.2f} EUR/MWh")
print(f"Δ MAE: {(base_err.abs().mean() - result.overall_mae):.2f} EUR/MWh")

# %% [markdown]
# # Teil 2 — BESS Dispatch-Backtest (HistGBM Open-Meteo-Prognose)
#
# Optimierung auf OOS-Prognose, Abrechnung real. Wetter-Features sind **kausal** für D-1 12:00
# (`open_meteo_previous_day2_causal`) — ehrlicher DA-Bidding-Proxy als SMARD-18-Uhr-Forecasts.

# %%
dispatch_start = pd.Timestamp(DISPATCH_START, tz=BERLIN)
dispatch_end = pd.Timestamp(DISPATCH_END, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

dispatch_mask = (result.forecasts.index >= dispatch_start) & (result.forecasts.index <= dispatch_end)
actual_dispatch = result.actuals.loc[dispatch_mask]
forecast_dispatch = result.forecasts.loc[dispatch_mask]

if actual_dispatch.empty:
    raise ValueError(
        f"Keine Prognosen im Dispatch-Fenster {DISPATCH_START}–{DISPATCH_END}. "
        "FIRST_TEST_MONTH oder DISPATCH_* anpassen."
    )

price_data = PriceSeries(
    prices=actual_dispatch,
    dt_hours=np.ones(len(actual_dispatch)),
)

bess_config = config_forecast_dispatch_for_window(
    DISPATCH_START,
    DISPATCH_END,
    case_path=CASE_CONFIG_PATH,
)

print("Open-Meteo HistGBM Dispatch-Backtest läuft ...")
dispatch_result, economics, forecast_used, _ = run_forecast_dispatch_backtest(
    bess_config,
    price_data,
    forecast_dispatch,
    backtest_start=DISPATCH_START,
    backtest_end=DISPATCH_END,
)

actual_v = actual_dispatch.reindex(forecast_used.index)
forecast_v = forecast_used
error = forecast_v - actual_v

print(f"Status: {dispatch_result.status}")
print("--- HistGBM Open-Meteo Dispatch Backtest ---")
print(f"Nettoerlös (Abrechnung real): {economics.net_revenue_eur:,.0f} EUR")
print(f"Vollzyklen: {economics.full_equivalent_cycles:.2f}")
print(f"Negativpreis-Anteil: {economics.negative_price_share_pct:.1f} %")
print(f"Erlös/MW/Jahr (hochgerechnet): {economics.revenue_per_mw_per_year_eur:,.0f} EUR/MW/a")
print(f"Prognose MAE im Dispatch-Fenster: {error.abs().mean():.2f} EUR/MWh")

# %% [markdown]
# ## Prognose vs. realisierter Preis (Dispatch-Fenster)

# %%
make_forecast_vs_actual_figure(
    actual_v,
    forecast_v,
    title=f"HistGBM Open-Meteo vs. DA-Preis — {DISPATCH_START} bis {DISPATCH_END}",
    forecast_label="HistGBM OOS (Open-Meteo previous_day2)",
    actual_color=ACTUAL_COLOR,
    forecast_color=FORECAST_COLOR,
).show()

# %% [markdown]
# ## Prognosefehler vs. Trading-Qualität

# %%
make_forecast_error_diag_figure(
    actual_v,
    forecast_v,
    title="Teil A — Rohfehler Open-Meteo HistGBM",
    error_color=ERROR_COLOR,
    forecast_color=FORECAST_COLOR,
).show()

# %%
dt_series = pd.Series(dispatch_result.dt_hours, index=dispatch_result.charge_mw.index)
cf = economics.cashflow.copy()
pairs = fifo_import_export_pairs(cf, dt_series)
pair_stats = arbitrage_pair_stats(
    pairs,
    bess_config.costs.trading_fee_eur_per_mwh,
    bess_config.costs.degradation_cost_eur_per_mwh_throughput,
)

print("--- Arbitrage je gepaarter MWh (FIFO) ---")
print(f"Gepaarte Energie: {pair_stats.total_mwh:,.1f} MWh in {pair_stats.n_lots:,} Lots")
print(f"Ø Netto-Spread: {pair_stats.avg_net_spread:.2f} EUR/MWh")
print(f"Anteil MWh mit positivem Netto-Spread: {pair_stats.pct_profitable:.1f} %")

make_arbitrage_joint_figure(pairs, pair_stats, charge_color=CHARGE_COLOR, discharge_color=DISCHARGE_COLOR).show()
make_spread_distribution_figure(pairs, pair_stats.round_trip_cost).show()
make_timing_quality_figure(cf, forecast_used, eps_mw=EPS_MW, charge_color=CHARGE_COLOR, discharge_color=DISCHARGE_COLOR).show()

# %% [markdown]
# ## Dispatch-Übersicht

# %%
create_dispatch_plot(
    dispatch_result,
    economics,
    title_suffix="[HistGBM Open-Meteo Dispatch Backtest]",
    forecast_prices=forecast_used,
).show()

# %% [markdown]
# ## Hinweis 15-min-Ära

# %%
qh_rows = len(load_smard_combined_dataframe(ROOT / "data")) - len(hourly_df)
print(
    f"15-min-Ära ab {DE_LU_DAY_AHEAD_QH_DELIVERY_START.date()}: "
    f"{qh_rows:,} Zeilen — nicht in diesem Backtest."
)
