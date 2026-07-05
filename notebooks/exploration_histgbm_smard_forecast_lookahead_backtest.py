# %% [markdown]
# # HistGradientBoosting Day-Ahead-Preisprognose — SMARD Systemprognosen (Lookahead-Experiment)
#
# **Daten:** SMARD Day-Ahead-Preise + ÜNB-Systemprognosen (Wind/PV/Last) als
# `public_system_forecast_proxy` — **nicht kausal** für Gate Closure 12:00 D-1.
# Für kausalen Wetter-Backtest: `exploration_histgbm_open_meteo_price_forecast_backtest.py`.
#
# **Zweites Modell** der Serie (Ridge → **HistGBM** → optional MLP).
#
# ## Warum HistGradientBoostingRegressor (sklearn)?
#
# | Kriterium | HistGBM | LightGBM/XGBoost | Ridge (Baseline) |
# |---|---|---|---|
# | Abhängigkeit | Bereits via scikit-learn | Extra Paket + Build | sklearn |
# | Tabellarische Features | Sehr gut (Bäume) | Sehr gut | Linear |
# | Nichtlinearität / Interaktionen | Automatisch via Splits | Automatisch | Nur mit manuellen Cross-Features |
# | Feature-Skalierung | Nicht nötig | Nicht nötig | StandardScaler nötig |
# | Overfitting-Kontrolle | `max_depth`, `min_samples_leaf`, Early Stopping | Analog | L2 (`alpha`) |
# | Interpretierbarkeit | `feature_importances_` | SHAP möglich | Koeffizienten (stärker) |
# | Prototyp-Geschwindigkeit | Histogram — schnell genug für monatliche Folds | Oft schneller | Am schnellsten |
#
# **Entscheidung:** HistGBM als **Modell 2** — gleiche kausale Features wie Ridge, fairer Vergleich
# ohne neue Dependencies. LightGBM erst, wenn HistGBM klar an Grenzen stößt.
#
# ## Hyperparameter (fix, kein Grid pro Fold)
#
# Bewusst **kein** Hyperparameter-Tuning innerhalb jedes Monats-Folds (zu langsam, Overfit-Risiko).
# Stattdessen konservative Defaults aus `src/price_forecast_gbm.py`:
#
# - `max_iter=400` + `early_stopping=True` — Training stoppt bei Validierungs-Plateau
# - `validation_fraction=0.1` — letzte 10 % der **chronologisch sortierten** Trainingszeilen
# - `learning_rate=0.08` — stabiler als 0.2+
# - `max_depth=8` — Interaktionen, aber nicht jeden Slot memorisieren
# - `min_samples_leaf=30` — ~30 Stunden pro Blatt → glattere Blätter
# - `l2_regularization=1.0` — sklearn-Default
#
# ## Kausale Features, Auflösung, Train/Test
#
# Identisch zu Ridge-SMARD-Lookahead — siehe `exploration_ridge_smard_forecast_lookahead_backtest.py` und `decisions.md`.
#
# ## SMARD-Systemprognosen = Lookahead-Experiment (Kurzfassung)
#
# SMARD „Day-Ahead“-Prognosen (Wind/PV/Last) kommen typischerweise **um 18:00 D-1** — **nach**
# Gate Closure 12:00 und DA-Ergebnis ~12:45. Wir nutzen sie als `public_system_forecast_proxy`:
# bewusstes **Lookahead-Experiment**, kein strikt kausaler 12:00-Bidding-Input. Ausführlich im
# Ridge-Notebook und `agent_memory/decisions.md`.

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
from plots import create_dispatch_plot  # noqa: E402
from price_forecast_features import (  # noqa: E402
    FORECAST_COLUMNS,
    SMARD_FORECAST_INPUT_MODE,
    load_smard_combined_dataframe,
    slice_hourly_regime,
)
from price_forecast_gbm import (  # noqa: E402
    HistGbmPriceForecastBacktestConfig,
    backtest_summary_table,
    run_histgbm_price_forecast_backtest,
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
FIRST_TEST_MONTH = "2022-01"
LAST_TEST_MONTH = "2025-09"
MIN_TRAIN_ROWS = 8_000

# %%
raw_df = load_smard_combined_dataframe(ROOT / "data")
hourly_df = slice_hourly_regime(raw_df)

print(f"Voller Datensatz: {raw_df.index.min().date()} -> {raw_df.index.max().date()} ({len(raw_df):,} Zeilen)")
print(
    f"Stündliche Ära:   {hourly_df.index.min().date()} -> {hourly_df.index.max().date()} "
    f"({len(hourly_df):,} Zeilen)"
)
print(f"Forecast-Spalten: {list(FORECAST_COLUMNS.keys())}")
print(
    f"SMARD-Systemforecast-Modus: {SMARD_FORECAST_INPUT_MODE} "
    "(Lookahead ~18:00 D-1 — kein strikt kausaler 12:00-Input)"
)

config = HistGbmPriceForecastBacktestConfig(
    first_test_month=FIRST_TEST_MONTH,
    last_test_month=LAST_TEST_MONTH,
    min_train_rows=MIN_TRAIN_ROWS,
    resolution_regime="hourly",
)

print("\nHistGBM-Konfiguration:")
for field in (
    "max_iter", "max_depth", "learning_rate", "min_samples_leaf",
    "l2_regularization", "early_stopping", "validation_fraction",
):
    print(f"  {field}: {getattr(config, field)}")

# %% [markdown]
# ## Backtest laufen lassen

# %%
result = run_histgbm_price_forecast_backtest(hourly_df, config)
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
sample_start = pd.Timestamp("2022-06-01", tz=BERLIN)
sample_end = pd.Timestamp("2022-06-14", tz=BERLIN)
mask = (forecast.index >= sample_start) & (forecast.index <= sample_end)
f_s = forecast.loc[mask]
a_s = actual.loc[mask]

fig_prices = go.Figure()
fig_prices.add_trace(
    go.Scatter(x=a_s.index, y=a_s.values, name="Tatsächlich", line=dict(color=ACTUAL_COLOR, width=2))
)
fig_prices.add_trace(
    go.Scatter(x=f_s.index, y=f_s.values, name="HistGBM-Prognose", line=dict(color=FORECAST_COLOR, width=2))
)
fig_prices.update_layout(
    title="HistGBM vs. realisierter DA-Preis — Stichprobe Juni 2022",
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
fig_err.update_layout(title="HistGBM Backtest — Fehler", template="plotly_white", height=420, showlegend=False)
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
    title="HistGBM: Prognose vs. Ist (downsampled)",
    xaxis_title="Tatsächlich EUR/MWh",
    yaxis_title="Prognose EUR/MWh",
    template="plotly_white",
    height=450,
)
fig_sc.show()

# %% [markdown]
# ## Feature Importances (letzter Fold)
#
# HistGBM hat **kein** `feature_importances_` wie RandomForest.
# Stattdessen: **Permutation Importance** auf Trainings-Stichprobe des letzten Folds
# (wie stark sinkt MAE, wenn ein Feature permutiert wird).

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
    title=f"HistGBM Permutation Importance — letzter Fold {last_month}",
    xaxis_title="Δ MAE (Permutation)",
    template="plotly_white",
    height=520,
)
fig_imp.show()

last_n_iter = int(result.fold_n_iter.iloc[-1]["n_iter"])
print(f"Early-Stopping nach {last_n_iter} Iterationen (letzter Fold)")

# %% [markdown]
# ## Baseline-Vergleich: SMA 30d vs. HistGBM

# %%
baseline = result.feature_frame.loc[forecast.index, "price_sma_30d_global"]
base_err = baseline - actual
print(f"Baseline SMA-30d global  MAE: {base_err.abs().mean():.2f} EUR/MWh")
print(f"HistGBM (alle Features)    MAE: {result.overall_mae:.2f} EUR/MWh")
print(f"Δ MAE: {(base_err.abs().mean() - result.overall_mae):.2f} EUR/MWh")

# %% [markdown]
# ## Hinweis 15-min-Ära

# %%
qh_rows = len(raw_df) - len(hourly_df)
print(
    f"15-min-Ära ab {DE_LU_DAY_AHEAD_QH_DELIVERY_START.date()}: "
    f"{qh_rows:,} Zeilen — nicht in diesem HistGBM-Backtest enthalten."
)

# %% [markdown]
# # Teil 2 — BESS Dispatch-Backtest (HistGBM-Prognose)
#
# Optimierung auf HistGBM-Prognose, Abrechnung mit realisierten Preisen (price-taker).
# **Lookahead:** SMARD-Systemforecasts im Modell sind `public_system_forecast_proxy` (~18:00 D-1) —
# Experiment, kein live-kausaler 12:00-DA-Test (siehe Ridge-Notebook / `decisions.md`).

# %%
dispatch_start = pd.Timestamp(DISPATCH_START, tz=BERLIN)
dispatch_end = pd.Timestamp(DISPATCH_END, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

dispatch_mask = (result.forecasts.index >= dispatch_start) & (result.forecasts.index <= dispatch_end)
actual_dispatch = result.actuals.loc[dispatch_mask]
forecast_dispatch = result.forecasts.loc[dispatch_mask]

if actual_dispatch.empty:
    raise ValueError(
        f"Keine HistGBM-Prognosen im Dispatch-Fenster {DISPATCH_START}–{DISPATCH_END}. "
        "FIRST_TEST_MONTH/LAST_TEST_MONTH oder DISPATCH_* anpassen."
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

print("HistGBM-Forecast-Dispatch-Backtest läuft (täglich rollierend) ...")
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
print("--- HistGBM Forecast Dispatch Backtest ---")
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
    title=f"HistGBM-Prognose vs. realisierter DA-Preis — {DISPATCH_START} bis {DISPATCH_END}",
    forecast_label="HistGBM-Prognose (OOS Walk-forward)",
    actual_color=ACTUAL_COLOR,
    forecast_color=FORECAST_COLOR,
).show()

# %% [markdown]
# ## Ein Tag im Detail

# %%
ZOOM_DAY = dispatch_start + pd.Timedelta(days=2)
day_local = actual_v.index.tz_convert(BERLIN).normalize()
zoom_mask = day_local == ZOOM_DAY.normalize()
actual_day = actual_v.loc[zoom_mask]
forecast_day = forecast_v.loc[zoom_mask]

fig_day = go.Figure()
fig_day.add_trace(
    go.Scatter(x=actual_day.index, y=actual_day.values, mode="lines+markers", name="Tatsächlich", line=dict(color=ACTUAL_COLOR))
)
fig_day.add_trace(
    go.Scatter(
        x=forecast_day.index,
        y=forecast_day.values,
        mode="lines+markers",
        name="HistGBM-Prognose",
        line=dict(color=FORECAST_COLOR, dash="dash"),
        marker=dict(symbol="diamond"),
    )
)
fig_day.update_layout(
    title=f"Einzeltag {ZOOM_DAY.date()}",
    xaxis_title="Uhrzeit (Europe/Berlin)",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=420,
    hovermode="x unified",
)
fig_day.show()

# %% [markdown]
# ## Prognosefehler vs. Trading-Qualität

# %%
make_forecast_error_diag_figure(
    actual_v,
    forecast_v,
    title="Teil A — Rohfehler HistGBM-Prognose (nicht gleich Trading-Qualität)",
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

print("--- Arbitrage je gepaarter MWh (FIFO Import → Export) ---")
print(f"Gepaarte Energie: {pair_stats.total_mwh:,.1f} MWh in {pair_stats.n_lots:,} Lots")
print(f"Ø Einkauf: {pair_stats.avg_buy:.2f} | Ø Verkauf: {pair_stats.avg_sell:.2f} EUR/MWh")
print(f"Ø Brutto-Spread: {pair_stats.avg_spread:.2f} | Ø Netto-Spread: {pair_stats.avg_net_spread:.2f} EUR/MWh")
print(f"Anteil MWh mit positivem Netto-Spread: {pair_stats.pct_profitable:.1f} %")
print(f"Regression Verkauf ~ Einkauf: Verkauf ≈ {pair_stats.slope:.3f}·Einkauf + {pair_stats.intercept:.1f}")

make_arbitrage_joint_figure(pairs, pair_stats, charge_color=CHARGE_COLOR, discharge_color=DISCHARGE_COLOR).show()
make_spread_distribution_figure(pairs, pair_stats.round_trip_cost).show()
make_timing_quality_figure(cf, forecast_used, eps_mw=EPS_MW, charge_color=CHARGE_COLOR, discharge_color=DISCHARGE_COLOR).show()

# %% [markdown]
# ## Dispatch-Übersicht

# %%
create_dispatch_plot(
    dispatch_result,
    economics,
    title_suffix="[HistGBM Forecast Dispatch Backtest]",
    forecast_prices=forecast_used,
).show()
