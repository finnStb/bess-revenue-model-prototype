# %% [markdown]
# # Ridge Day-Ahead-Preisprognose — SMARD Systemprognosen (Lookahead-Experiment)
#
# **Daten:** SMARD Day-Ahead-Preise + ÜNB-Systemprognosen (Wind/PV/Last) als
# `public_system_forecast_proxy` — **nicht kausal** für Gate Closure 12:00 D-1.
# Nur als dokumentiertes Lookahead-Experiment; für ehrlichen Vergleich siehe
# `exploration_ridge_open_meteo_price_forecast_backtest.py`.
#
# **Erstes Modell** einer geplanten Serie (Ridge → HistGBM → optional MLP).
#
# ## Warum Ridge zuerst?
#
# | Kriterium | Ridge |
# |---|---|
# | Erklärbarkeit | Koeffizienten direkt interpretierbar (Vorzeichen, relative Stärke) |
# | Datenbedarf | Gering — ~50k stündliche Slots reichen für ~18 Features |
# | Overfitting | L2-Regularisierung dämpft korrelierte Forecasts + Lags |
# | Geschwindigkeit | Fit pro Monats-Fold in Sekunden — schnelle Baseline |
#
# ElasticNet / LightGBM / MLP kommen **bewusst später**, wenn Feature-Design und
# Backtest-Logik mit Ridge validiert sind.
#
# ## Features — strikt kausal vs. Lookahead-Experiment
#
# ### Strikt kausal für D-1 12:00 CET (Gate Closure)
#
# - **Preis-Lags / Rolling / SMA** nur aus realisierten Preisen mit `delivery < auction`
# - **Kalender** (sin/cos Tageszeit, sin/cos Jahrestag, Wochentag, Wochenende, Feiertag)
# - **`price_sma_30d_global`**: 30-Tage-Mittel aller Slots vor der Auktion
#
# ### Lookahead-Experiment: SMARD-Systemprognosen (`public_system_forecast_proxy`)
#
# - PV, Wind on/offshore, Last, Residuallast — **keine Actuals**, aber **zeitlich zu spät** für echte
#   DA-Gebote (siehe nächster Abschnitt)
#
# ## SMARD „Day-Ahead“-Prognosen — **nicht** der 12:00-Bidding-Input
#
# Die SMARD-ÜNB-Prognosen sind sehr wahrscheinlich **kein** Input für eigene Day-Ahead-Gebote vor
# 12:00. Sie sind **Transparenz-/Systemprognosen für den Folgetag**, typischerweise **nach** der
# Day-Ahead-Auktion veröffentlicht — nützlich für Analyse, Intraday, Systembetrieb und Öffentlichkeit.
#
# „Day-Ahead“ hier ≈ *Prognose für den nächsten Liefertag*, nicht zwingend *vor der DA-Auktion
# verfügbar*.
#
# ```text
# 12:00 D-1  → Day-Ahead-Gebote müssen abgegeben sein (EPEX Gate Closure)
# ca. 12:45  → Day-Ahead-Ergebnis / Clearingpreise
# 18:00 D-1  → SMARD Day-Ahead-Prognosen Wind/PV/Last (ÜNB)
# 08:00 D    → Forecast-Update (SMARD: mind. eine Aktualisierung am Morgen)
# ```
#
# **18:00 ist zu spät für die DA-Auktion desselben Liefertags.**
#
# Wir nutzen die Forecasts trotzdem als **bewusstes Experiment** (`public_system_forecast_proxy`):
# Wie viel Signal steckt in öffentlichen Systemprognosen, *wenn* man sie in die Optimierung
# einfließen lassen könnte? Das ist **Lookahead** — kein strikt kausaler 12:00-Backtest — aber
# sauber dokumentiert interessanter als so zu tun, als wären 18-Uhr-SMARD-Daten echte Gebots-Inputs.
#
# Quellen: [EPEX Basics](https://www.epexspot.com/en/basicspowermarket),
# [SMARD Forecast data](https://www.smard.de/page/en/wiki-article/5884/206318),
# `agent_memory/decisions.md`.
#
# ## Auflösung (wichtig!)
#
# Ab **01.10.2025** sind Day-Ahead-Preise 15-minütig, davor stündlich.
# Ein lineares Modell **mischt diese Regime nicht** — Backtest hier nur auf der
# **stündlichen Ära** (längerer, homogener Zeitraum). 15-min-Backtest = separater Schritt.
#
# ## Train / Test
#
# Expanding Window, monatliche Test-Folds:
# - Train: alle Zeilen mit `auction_ts < Monatsanfang`
# - Test: Liefer-Slots im Testmonat
# - **Keine Überlappung** auf Preis-Features; SMARD-Forecasts = dokumentiertes Lookahead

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
    FEATURE_COLUMNS,
    FORECAST_COLUMNS,
    SMARD_FORECAST_INPUT_MODE,
    load_smard_combined_dataframe,
    slice_hourly_regime,
)
from price_forecast_ridge import (  # noqa: E402
    RidgePriceForecastBacktestConfig,
    backtest_summary_table,
    run_ridge_price_forecast_backtest,
)

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

ACTUAL_COLOR = "#2563eb"
FORECAST_COLOR = "#ea580c"
ERROR_COLOR = "#7c3aed"
CHARGE_COLOR = "#f59e0b"
DISCHARGE_COLOR = "#2563eb"
EPS_MW = 0.01

# BESS-Dispatch-Fenster (muss in Ridge-Testperiode liegen, stündliche Ära)
DISPATCH_START = "2025-08-01"
DISPATCH_END = "2025-09-30"
CASE_CONFIG_PATH = ROOT / "configs" / "default.yaml"

# %% [markdown]
# ## Einstellungen

# %%
FIRST_TEST_MONTH = "2022-01"   # erste Test-Fold (Train davor = inkl. Energiekrise im Training)
LAST_TEST_MONTH = "2025-09"    # letzter Testmonat stündlicher Ära (vor 15-min-Stichtag)
MIN_TRAIN_ROWS = 8_000

# %%
raw_df = load_smard_combined_dataframe(ROOT / "data")
hourly_df = slice_hourly_regime(raw_df)

print(f"Voller Datensatz: {raw_df.index.min().date()} -> {raw_df.index.max().date()} ({len(raw_df):,} Zeilen)")
print(
    f"Stündliche Ära:   {hourly_df.index.min().date()} -> {hourly_df.index.max().date()} "
    f"({len(hourly_df):,} Zeilen)"
)
print(f"Forecast-Spalten (nur Prognosen, keine Actuals): {list(FORECAST_COLUMNS.keys())}")
print(
    f"SMARD-Systemforecast-Modus: {SMARD_FORECAST_INPUT_MODE} "
    "(Lookahead ~18:00 D-1 — kein strikt kausaler 12:00-Input)"
)

config = RidgePriceForecastBacktestConfig(
    first_test_month=FIRST_TEST_MONTH,
    last_test_month=LAST_TEST_MONTH,
    min_train_rows=MIN_TRAIN_ROWS,
    resolution_regime="hourly",
)

# %% [markdown]
# ## Backtest laufen lassen

# %%
result = run_ridge_price_forecast_backtest(hourly_df, config)
summary = backtest_summary_table(result)

forecast = result.forecasts
actual = result.actuals
error = forecast - actual

print(f"Test-Folds: {len(result.fold_results)}")
print(f"Gesamt MAE:  {result.overall_mae:.2f} EUR/MWh")
print(f"Gesamt RMSE: {result.overall_rmse:.2f} EUR/MWh")
print(f"Test-Slots:  {len(forecast):,}")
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
    go.Scatter(x=f_s.index, y=f_s.values, name="Ridge-Prognose", line=dict(color=FORECAST_COLOR, width=2))
)
fig_prices.update_layout(
    title="Ridge vs. realisierter DA-Preis — Stichprobe Juni 2022 (Energiekrise)",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=450,
)
fig_prices.show()

# %% [markdown]
# ## Fehlerverteilung & Monats-MAE

# %%
fig_err = make_subplots(rows=1, cols=2, subplot_titles=("Fehlerverteilung", "MAE je Testmonat"))
fig_err.add_trace(go.Histogram(x=error.values, nbinsx=80, marker_color="#7c3aed"), row=1, col=1)
fig_err.add_trace(
    go.Bar(x=summary["test_month"], y=summary["mae"], marker_color="#2563eb"),
    row=1,
    col=2,
)
fig_err.update_xaxes(title_text="EUR/MWh", row=1, col=1)
fig_err.update_yaxes(title_text="Anzahl", row=1, col=1)
fig_err.update_yaxes(title_text="MAE", row=1, col=2)
fig_err.update_layout(title="Ridge Backtest — Fehler", template="plotly_white", height=420, showlegend=False)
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
        marker=dict(size=4, opacity=0.25, color="#0f766e"),
    )
)
lo, hi = sc["actual"].min(), sc["actual"].max()
fig_sc.add_trace(
    go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="y=x")
)
fig_sc.update_layout(
    title="Ridge: Prognose vs. Ist (downsampled)",
    xaxis_title="Tatsächlich EUR/MWh",
    yaxis_title="Prognose EUR/MWh",
    template="plotly_white",
    height=450,
)
fig_sc.show()

# %% [markdown]
# ## Feature-Koeffizienten (letzter Fold)
#
# Standardisierte Features → Koeffizienten vergleichbar (relative Wichtigkeit).

# %%
last_coef = result.coefficients.iloc[-1]
coef_vals = last_coef[FEATURE_COLUMNS].astype(float)
coef_sorted = coef_vals.sort_values(key=abs, ascending=True)

fig_coef = go.Figure(
    go.Bar(
        x=coef_sorted.values,
        y=coef_sorted.index,
        orientation="h",
        marker_color=np.where(coef_sorted.values >= 0, "#16a34a", "#dc2626"),
    )
)
fig_coef.update_layout(
    title=f"Ridge-Koeffizienten (standardisiert) — Fold {last_coef['test_month']}",
    xaxis_title="Koeffizient",
    template="plotly_white",
    height=520,
)
fig_coef.show()

print(f"Gewähltes alpha (letzter Fold): {last_coef['alpha']:.4g}")

# %% [markdown]
# ## Baseline-Vergleich: SMA 30d vs. Ridge
#
# Zeigt, wie viel die übrigen Features über die langsame Preis-Baseline hinaus liefern.

# %%
baseline = result.feature_frame.loc[forecast.index, "price_sma_30d_global"]
base_err = baseline - actual
print(f"Baseline SMA-30d global  MAE: {base_err.abs().mean():.2f} EUR/MWh")
print(f"Ridge (alle Features)    MAE: {result.overall_mae:.2f} EUR/MWh")
print(f"Δ MAE: {(base_err.abs().mean() - result.overall_mae):.2f} EUR/MWh")

# %% [markdown]
# ## Hinweis 15-min-Ära
#
# Daten ab `2025-10-01` sind 15-minütig — für Ridge aktuell **ausgeschlossen**.
# Nächster Schritt (nach Review): separater 15-min-Backtest oder Aggregation auf Stunde.

# %%
qh_rows = len(raw_df) - len(hourly_df)
print(
    f"15-min-Ära ab {DE_LU_DAY_AHEAD_QH_DELIVERY_START.date()}: "
    f"{qh_rows:,} Zeilen — nicht in diesem Ridge-Backtest enthalten."
)

# %% [markdown]
# # Teil 2 — BESS Dispatch-Backtest (Ridge-Prognose)
#
# Wie beim Naive-Modus:
# - **Optimierung** auf Ridge-Prognosepreise (täglich rollierendes MILP)
# - **Abrechnung** mit realisierten SMARD Day-Ahead-Preisen
# - **Price-Taker:** alle vom MILP geplanten MW clearen zum Clearingpreis
#
# **Hinweis Lookahead:** Die Ridge-Prognose enthält SMARD-Systemforecasts (`public_system_forecast_proxy`),
# die erst ~18:00 D-1 veröffentlicht werden — nicht strikt verfügbar vor 12:00-Geboten. Der Dispatch-Backtest
# ist daher ein **Experiment**, wie viel Mehrwert öffentliche Forecasts liefern *könnten*, kein live-kausaler
# DA-Bidding-Test. Preis-Lags im Modell bleiben kausal.

# %%
dispatch_start = pd.Timestamp(DISPATCH_START, tz=BERLIN)
dispatch_end = pd.Timestamp(DISPATCH_END, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

dispatch_mask = (result.forecasts.index >= dispatch_start) & (result.forecasts.index <= dispatch_end)
actual_dispatch = result.actuals.loc[dispatch_mask]
forecast_dispatch = result.forecasts.loc[dispatch_mask]

if actual_dispatch.empty:
    raise ValueError(
        f"Keine Ridge-Prognosen im Dispatch-Fenster {DISPATCH_START}–{DISPATCH_END}. "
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

print("Ridge-Forecast-Dispatch-Backtest läuft (täglich rollierend) ...")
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
print("--- Ridge Forecast Dispatch Backtest ---")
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
    title=f"Ridge-Prognose vs. realisierter DA-Preis — {DISPATCH_START} bis {DISPATCH_END}",
    forecast_label="Ridge-Prognose (OOS Walk-forward)",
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
        name="Ridge-Prognose",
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
#
# **Teil A:** Rohfehler Prognose vs. Ist — sagt wenig über Arbitrage.
# **Teil B:** FIFO-gepaarte Import/Export-MWh und Spread-Analyse.

# %%
make_forecast_error_diag_figure(
    actual_v,
    forecast_v,
    title="Teil A — Rohfehler Ridge-Prognose (nicht gleich Trading-Qualität)",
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
    title_suffix="[Ridge Forecast Dispatch Backtest]",
    forecast_prices=forecast_used,
).show()
