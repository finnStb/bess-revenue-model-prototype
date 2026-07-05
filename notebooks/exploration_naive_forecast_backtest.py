# %% [markdown]
# # Naive Forecast Backtest — BESS Dispatch Exploration
#
# **Kausaler Backtest:** Optimierung auf eine **naive Prognose**, Abrechnung mit **echten**
# SMARD Day-Ahead-Preisen. Im Gegensatz zum Oracle-Modus kennt das Modell die realisierten
# Preise beim Bieten **nicht** — es sieht nur den Slot-Durchschnitt der letzten 72 h vor
# der DA-Auktion (D-1 12:00).
#
# | Schritt | Was passiert |
# |---|---|
# | Prognose | Mittel gleicher Uhrzeit in [Auktion−72h, Auktion) |
# | Optimierung | MILP auf Prognosepreisen (täglich rollierend) |
# | Abrechnung | Cashflow mit tatsächlichen Clearingpreisen |
# | SoC | wird von Liefertag zu Liefertag übertragen |
#
# **⚠️ Price-Taker-Annahme:**
# Die Optimierung liefert **MW-Mengen**, keine Gebote. Es wird angenommen, dass
# **alle geplanten Slots zum Clearingpreis clearen** (pay-as-cleared) — entspricht
# aggressivem Bieten (Kauf ans Limit, Verkauf ans Minimum), ohne Nicht-Clearing
# zu modellieren. Details: `agent_memory/knowledge/backtesting_modes.md`
#
# Config: `configs/default.yaml` (Anlagefall) + Naive-Laufmodus im Code

# %%
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from case_config import load_case_config, with_naive_forecast_backtest
from data_loader import (  # noqa: E402
    BERLIN,
    DE_LU_DAY_AHEAD_QH_DELIVERY_START,
    NAIVE_FORECAST_MODE,
    load_prices,
    print_simulation_mode_banner,
)
from forecast import (  # noqa: E402
    expected_samples_per_slot,
    forecast_naive_same_slot_mean,
    warmup_load_start,
)
from naive_backtest import run_naive_forecast_backtest  # noqa: E402
from plots import create_dispatch_plot  # noqa: E402

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

NAIVE_BANNER = """
======================================================================
  NAIVE FORECAST BACKTEST — kausal, nicht Perfect Foresight
  Optimierung auf Slot-Mittel (72h vor D-1 12:00), Abrechnung real.
  Annahme: Price-Taker — alle optimierten MW clearen zum Clearingpreis.
======================================================================
"""
print(NAIVE_BANNER)

# %% [markdown]
# ## Einstellungen
#
# Kurzer Analysezeitraum (`SIM_START` … `SIM_END`) für schnelle Läufe.
# Warmup-Historie wird automatisch via `warmup_load_start` vor `SIM_START` geladen —
# nur für die Prognose, nicht in den Backtest-KPIs.

# %%
DATA_SOURCE = "smard"  # "smard" | "synthetic"
SIM_START = "2025-08-01"
SIM_END = "2025-09-30"
CASE_CONFIG_PATH = ROOT / "configs" / "default.yaml"

ACTUAL_COLOR = "#2563eb"
FORECAST_COLOR = "#ea580c"
ERROR_COLOR = "#7c3aed"


def load_start_with_warmup(sim_start: str, forecast_cfg) -> str:
    return warmup_load_start(
        sim_start,
        forecast_cfg.lookback_hours,
        forecast_cfg.auction_hour,
        forecast_cfg.auction_minute,
    ).strftime("%Y-%m-%d")


base_config = with_naive_forecast_backtest(load_case_config(CASE_CONFIG_PATH))
print_simulation_mode_banner(base_config)
sim = base_config.simulation
fc = base_config.forecast

if sim.mode != NAIVE_FORECAST_MODE:
    print(f"WARNUNG: Erwartet mode={NAIVE_FORECAST_MODE!r}, got {sim.mode!r}")
if fc is None:
    raise ValueError("Config braucht einen 'forecast'-Block.")

load_start = load_start_with_warmup(SIM_START, fc)

if DATA_SOURCE == "smard":
    config = replace(
        base_config,
        simulation=replace(
            sim,
            data_source="csv",
            price_csv="auto",
            start=load_start,
            end=SIM_END,
            timestep_hours="auto",
        ),
    )
    print("Daten: SMARD (price_csv=auto)")
elif DATA_SOURCE == "synthetic":
    config = replace(
        base_config,
        simulation=replace(
            sim,
            start=load_start,
            end=SIM_END,
            data_source="synthetic",
        ),
    )
    print("Daten: synthetisch")
else:
    raise ValueError('DATA_SOURCE muss "smard" oder "synthetic" sein')

print(f"Laden: {load_start} -> {SIM_END} (Warmup bis Backtest-Start {SIM_START})")
print(
    f"Prognose: {fc.method}, {fc.lookback_hours}h Lookback, "
    f"Auktion D-1 {fc.auction_hour:02d}:{fc.auction_minute:02d}"
)

# %%
price_data = load_prices(config, ROOT / "data")
actual_all = price_data.prices

forecast_all, meta = forecast_naive_same_slot_mean(
    actual_all,
    lookback_hours=fc.lookback_hours,
    auction_hour=fc.auction_hour,
    auction_minute=fc.auction_minute,
)

analysis_start = pd.Timestamp(SIM_START, tz=BERLIN)
analysis_end = pd.Timestamp(SIM_END, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
mask = (actual_all.index >= analysis_start) & (actual_all.index <= analysis_end)

actual = actual_all.loc[mask]
forecast = forecast_all.loc[mask]
valid = forecast.notna()
actual_v = actual.loc[valid]
forecast_v = forecast.loc[valid]
error = forecast_v - actual_v
expected_n = expected_samples_per_slot(fc.lookback_hours)
warmup_meta = meta.loc[meta["delivery_ts"].isin(actual_v.index)]
n_on_start = warmup_meta.loc[
    warmup_meta["delivery_ts"].dt.normalize() == analysis_start.normalize(), "n_samples"
]
if len(n_on_start) > 0:
    print(
        f"Warmup-Check Backtest-Start {SIM_START}: "
        f"n_samples min={n_on_start.min()}, max={n_on_start.max()} "
        f"(erwartet {expected_n} je Slot)"
    )
    if n_on_start.min() < expected_n:
        print("WARNUNG: Unvollständige Prognose — mehr Historie laden oder load_start prüfen.")

print(f"Schritte gesamt: {len(actual_all):,} | Analysefenster: {len(actual):,}")
print(f"Gültige Prognosen im Fenster: {len(forecast_v):,} ({price_data.resolution_summary})")
print(f"Tatsächlich  EUR/MWh: min={actual_v.min():.2f}, max={actual_v.max():.2f}, Ø={actual_v.mean():.2f}")
print(f"Prognose     EUR/MWh: min={forecast_v.min():.2f}, max={forecast_v.max():.2f}, Ø={forecast_v.mean():.2f}")
print(f"Fehler MAE: {error.abs().mean():.2f} | RMSE: {np.sqrt((error**2).mean()):.2f} EUR/MWh")
if actual.index.min() < DE_LU_DAY_AHEAD_QH_DELIVERY_START < actual.index.max():
    print("Hinweis: Zeitraum überspannt 01.10.2025 — gemischte Schrittweiten.")

# %% [markdown]
# ## Prognose vs. realisierter Preis
#
# Beide Linien teilen **dieselben Zeitstempel** — die Prognose ist der Mittelwert,
# den das Modell zum Bietezeitpunkt für genau diesen Liefer-Slot annimmt.

# %%
fig_prices = go.Figure()
fig_prices.add_trace(
    go.Scatter(
        x=actual_v.index,
        y=actual_v.values,
        mode="lines",
        name="Tatsächlicher DA-Preis",
        line=dict(color=ACTUAL_COLOR, width=2),
    )
)
fig_prices.add_trace(
    go.Scatter(
        x=forecast_v.index,
        y=forecast_v.values,
        mode="lines",
        name=f"Naive Prognose ({fc.lookback_hours}h Slot-Mittel)",
        line=dict(color=FORECAST_COLOR, width=2, dash="dash"),
    )
)
fig_prices.update_layout(
    title=f"Prognose vs. realisierter Day-Ahead-Preis — {SIM_START} bis {SIM_END}",
    xaxis_title="Zeit (Europe/Berlin)",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    hovermode="x unified",
)
fig_prices.show()

# %% [markdown]
# ## Ein Tag im Detail
#
# Zoom auf einen Liefertag: Prognose „glättet“ wiederkehrende Slot-Muster,
# Abweichungen zeigen Überraschungen am Markt.

# %%
ZOOM_DAY = pd.Timestamp(SIM_START, tz=BERLIN) + pd.Timedelta(days=2)
day_local = actual_v.index.tz_convert(BERLIN).normalize()
zoom_mask = day_local == ZOOM_DAY.normalize()
actual_day = actual_v.loc[zoom_mask]
forecast_day = forecast_v.loc[zoom_mask]

fig_day = go.Figure()
fig_day.add_trace(
    go.Scatter(
        x=actual_day.index,
        y=actual_day.values,
        mode="lines+markers",
        name="Tatsächlich",
        line=dict(color=ACTUAL_COLOR),
        marker=dict(size=5),
    )
)
fig_day.add_trace(
    go.Scatter(
        x=forecast_day.index,
        y=forecast_day.values,
        mode="lines+markers",
        name="Prognose",
        line=dict(color=FORECAST_COLOR, dash="dash"),
        marker=dict(size=5, symbol="diamond"),
    )
)
fig_day.update_layout(
    title=f"Einzeltag {ZOOM_DAY.date()} — gleiche Timestamps, Prognose über Ist-Preis",
    xaxis_title="Uhrzeit (Europe/Berlin)",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=420,
    hovermode="x unified",
)
fig_day.show()

# %% [markdown]
# ## Backtest: Optimierung auf Prognose, Abrechnung real
#
# Täglich ein MILP — dauert etwas länger als Oracle, aber mit kurzem Zeitraum ok.
# Wird **vor** der Prognose-Auswertung ausgeführt, damit wir Trading-Nutzen messen können.

# %%
print("Naive-Forecast-Backtest läuft (täglich rollierend) ...")
result, economics, forecast_used, _ = run_naive_forecast_backtest(
    config,
    price_data,
    fc,
    backtest_start=SIM_START,
    backtest_end=SIM_END,
)

print(f"Status: {result.status}")
print("--- Naive Forecast Backtest ---")
print(f"Nettoerlös (Abrechnung real): {economics.net_revenue_eur:,.0f} EUR")
print(f"Vollzyklen: {economics.full_equivalent_cycles:.2f}")
print(f"Negativpreis-Anteil: {economics.negative_price_share_pct:.1f} %")
print(f"Erlös/MW/Jahr (hochgerechnet): {economics.revenue_per_mw_per_year_eur:,.0f} EUR/MW/a")

# %% [markdown]
# ## Prognosefehler, Korrelation & Trading-Nutzen
#
# **Oben (Rohfehler):** Wie weit liegt die Prognose vom Ist-Preis entfernt? Das sagt wenig
# über Arbitrage — ein Slot kann „falsch“ prognostiziert sein, der Trade trotzdem gut.
#
# **Unten (Trading-Nutzen):** FIFO-Paarung: jede exportierte MWh wird mit der
# zuvor importierten MWh (Einkaufspreis) und dem Verkaufspreis verknüpft.
# Joint-Plot mit Dichte, Regression und Break-even — plus Timing-Qualität pro Slot.

# %%
# --- Teil A: Rohfehler (wie bisher) ---
fig_diag = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Prognosefehler über Zeit", "Prognose vs. Ist (Scatter)"),
    horizontal_spacing=0.08,
)

fig_diag.add_trace(
    go.Scatter(
        x=error.index,
        y=error.values,
        mode="lines",
        name="Fehler",
        line=dict(color=ERROR_COLOR, width=1),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig_diag.add_hline(y=0, line_dash="dot", line_color="#94a3b8", row=1, col=1)

fig_diag.add_trace(
    go.Scatter(
        x=actual_v.values,
        y=forecast_v.values,
        mode="markers",
        name="Slots",
        marker=dict(color=FORECAST_COLOR, size=5, opacity=0.55),
        showlegend=False,
    ),
    row=1,
    col=2,
)
lo = min(actual_v.min(), forecast_v.min())
hi = max(actual_v.max(), forecast_v.max())
fig_diag.add_trace(
    go.Scatter(
        x=[lo, hi],
        y=[lo, hi],
        mode="lines",
        line=dict(color="#94a3b8", dash="dot"),
        name="Perfekte Prognose",
        showlegend=True,
    ),
    row=1,
    col=2,
)

fig_diag.update_xaxes(title_text="Zeit", row=1, col=1)
fig_diag.update_yaxes(title_text="EUR/MWh", row=1, col=1)
fig_diag.update_xaxes(title_text="Tatsächlich EUR/MWh", row=1, col=2)
fig_diag.update_yaxes(title_text="Prognose EUR/MWh", row=1, col=2)
fig_diag.update_layout(
    title="Teil A — Rohfehler der Prognose (nicht gleich Trading-Qualität)",
    template="plotly_white",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.08),
)
fig_diag.show()

# %%
# --- Teil B: Arbitrage-Spreads (Einkauf vs. Verkauf je MWh) ---
EPS_MW = 0.01
CHARGE_COLOR = "#f59e0b"
DISCHARGE_COLOR = "#2563eb"


def fifo_import_export_pairs(cashflow: pd.DataFrame, dt_by_ts: pd.Series, eps: float = 1e-6) -> pd.DataFrame:
    """FIFO: jede Entlade-MWh mit ältester Lade-MWh paaren → Einkaufs- & Verkaufspreis."""
    queue: list[list] = []
    rows: list[dict] = []

    for ts, row in cashflow.iterrows():
        dt = float(dt_by_ts.loc[ts])
        price = float(row["price_eur_per_mwh"])
        import_mwh = float(row["charge_mw"]) * dt
        export_mwh = float(row["discharge_mw"]) * dt

        if import_mwh > eps:
            queue.append([import_mwh, price, ts])

        remaining_export = export_mwh
        while remaining_export > eps and queue:
            lot_mwh, buy_price, buy_ts = queue[0]
            matched = min(remaining_export, lot_mwh)
            rows.append(
                {
                    "buy_price_eur_per_mwh": buy_price,
                    "sell_price_eur_per_mwh": price,
                    "mwh": matched,
                    "spread_eur_per_mwh": price - buy_price,
                    "buy_ts": buy_ts,
                    "sell_ts": ts,
                }
            )
            lot_mwh -= matched
            remaining_export -= matched
            if lot_mwh <= eps:
                queue.pop(0)
            else:
                queue[0][0] = lot_mwh

    return pd.DataFrame(rows)


dt_series = pd.Series(result.dt_hours, index=result.charge_mw.index)
cf = economics.cashflow.copy()
pairs = fifo_import_export_pairs(cf, dt_series)

fee = config.costs.trading_fee_eur_per_mwh
degr = config.costs.degradation_cost_eur_per_mwh_throughput
round_trip_cost = 2 * fee + 2 * degr  # Handel + Degradation je Import-/Export-MWh

pairs["net_spread_eur_per_mwh"] = pairs["spread_eur_per_mwh"] - round_trip_cost
pairs["profitable"] = pairs["net_spread_eur_per_mwh"] > 0

total_mwh = pairs["mwh"].sum()
w = pairs["mwh"].values
avg_buy = np.average(pairs["buy_price_eur_per_mwh"], weights=w)
avg_sell = np.average(pairs["sell_price_eur_per_mwh"], weights=w)
avg_spread = np.average(pairs["spread_eur_per_mwh"], weights=w)
avg_net_spread = np.average(pairs["net_spread_eur_per_mwh"], weights=w)
pct_profitable = 100.0 * pairs.loc[pairs["profitable"], "mwh"].sum() / total_mwh if total_mwh else 0.0

slope, intercept = np.polyfit(pairs["buy_price_eur_per_mwh"], pairs["sell_price_eur_per_mwh"], w=w, deg=1)
buy_min = float(pairs["buy_price_eur_per_mwh"].min())
buy_max = float(pairs["buy_price_eur_per_mwh"].max())
sell_min = float(pairs["sell_price_eur_per_mwh"].min())
sell_max = float(pairs["sell_price_eur_per_mwh"].max())

x_line = np.linspace(buy_min, buy_max, 100)
y_reg = slope * x_line + intercept

# Break-even nur im Schnitt mit der Dichtemap zeichnen (y=x bzw. y=x+Kosten sonst
# unterhalb der Masse → Plotly skaliert die Y-Achse zu weit nach unten).
x_lo_brutto = max(buy_min, sell_min)
x_hi_brutto = min(buy_max, sell_max)
if x_lo_brutto < x_hi_brutto:
    x_line_brutto = np.linspace(x_lo_brutto, x_hi_brutto, 100)
    y_line_brutto = x_line_brutto
else:
    x_line_brutto = y_line_brutto = np.array([])

x_lo_netto = max(buy_min, sell_min - round_trip_cost)
x_hi_netto = min(buy_max, sell_max - round_trip_cost)
if x_lo_netto < x_hi_netto:
    x_line_netto = np.linspace(x_lo_netto, x_hi_netto, 100)
    y_line_netto = x_line_netto + round_trip_cost
else:
    x_line_netto = y_line_netto = np.array([])

print("--- Arbitrage je gepaarter MWh (FIFO Import → Export) ---")
print(f"Gepaarte Energie: {total_mwh:,.1f} MWh in {len(pairs):,} Lots")
print(f"Ø Einkauf: {avg_buy:.2f} | Ø Verkauf: {avg_sell:.2f} EUR/MWh")
print(f"Ø Brutto-Spread: {avg_spread:.2f} | Ø Netto-Spread (nach Kosten): {avg_net_spread:.2f} EUR/MWh")
print(f"Anteil MWh mit positivem Netto-Spread: {pct_profitable:.1f} %")
print(f"Regression Verkauf ~ Einkauf: Verkauf ≈ {slope:.3f}·Einkauf + {intercept:.1f}")


def weighted_hist1d(values: np.ndarray, weights: np.ndarray, bins: int = 32):
    counts, edges = np.histogram(values, bins=bins, weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0])
    return centers, counts, width


def weighted_hist2d(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray, bins: int = 36
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, xedges, yedges = np.histogram2d(x, y, bins=bins, weights=weights)
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    return h.T, xc, yc


buy_x = pairs["buy_price_eur_per_mwh"].values
sell_y = pairs["sell_price_eur_per_mwh"].values
mwh_w = pairs["mwh"].values

buy_centers, buy_counts, buy_w = weighted_hist1d(buy_x, mwh_w)
sell_centers, sell_counts, sell_w = weighted_hist1d(sell_y, mwh_w)
h2d, x_centers, y_centers = weighted_hist2d(buy_x, sell_y, mwh_w)

# Joint-Plot: Dichte + Regression + Break-even (numpy-gewichtet → Bar/Heatmap)
fig_spread = make_subplots(
    rows=2,
    cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    column_widths=[0.8, 0.2],
    row_heights=[0.22, 0.78],
    vertical_spacing=0.04,
    horizontal_spacing=0.04,
    specs=[[{"type": "xy"}, None], [{"type": "xy"}, {"type": "xy"}]],
)

fig_spread.add_trace(
    go.Bar(
        x=buy_centers,
        y=buy_counts,
        width=buy_w,
        name="Einkauf (Rand)",
        marker_color=CHARGE_COLOR,
        opacity=0.85,
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig_spread.add_trace(
    go.Heatmap(
        x=x_centers,
        y=y_centers,
        z=h2d,
        colorscale="Blues",
        showscale=True,
        colorbar=dict(title="MWh", len=0.55, y=0.35),
        hovertemplate="Einkauf: %{x:.1f}<br>Verkauf: %{y:.1f}<br>MWh: %{z:.2f}<extra></extra>",
    ),
    row=2,
    col=1,
)
fig_spread.add_trace(
    go.Bar(
        x=sell_counts,
        y=sell_centers,
        orientation="h",
        width=sell_w,
        name="Verkauf (Rand)",
        marker_color=DISCHARGE_COLOR,
        opacity=0.85,
        showlegend=False,
    ),
    row=2,
    col=2,
)
fig_spread.add_trace(
    go.Scatter(
        x=x_line,
        y=y_reg,
        mode="lines",
        name=f"Regression (gewichtet)",
        line=dict(color="#7c3aed", width=2),
    ),
    row=2,
    col=1,
)
if len(x_line_brutto):
    fig_spread.add_trace(
        go.Scatter(
            x=x_line_brutto,
            y=y_line_brutto,
            mode="lines",
            name="Break-even brutto (Verkauf = Einkauf)",
            line=dict(color="#94a3b8", dash="dot"),
        ),
        row=2,
        col=1,
    )
if len(x_line_netto):
    fig_spread.add_trace(
        go.Scatter(
            x=x_line_netto,
            y=y_line_netto,
            mode="lines",
            name=f"Break-even netto (+{round_trip_cost:.1f} EUR/MWh Kosten)",
            line=dict(color="#dc2626", dash="dash"),
        ),
        row=2,
        col=1,
    )
fig_spread.update_layout(
    title="Teil B — Einkaufs- vs. Verkaufspreis je gepaarter MWh (Dichte, Regression, Break-even)",
    template="plotly_white",
    height=620,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
fig_spread.update_xaxes(title_text="Einkaufspreis (Import) EUR/MWh", row=2, col=1)
fig_spread.update_yaxes(title_text="Verkaufspreis (Export) EUR/MWh", row=2, col=1)
fig_spread.update_xaxes(showticklabels=False, row=1, col=1)
fig_spread.update_yaxes(showticklabels=False, row=2, col=2)
fig_spread.show()

# Verteilung Netto-Spread (wo liegt die Masse — gut vs. schlecht?)
spread_vals = pairs["net_spread_eur_per_mwh"].values
spread_edges = np.histogram_bin_edges(spread_vals, bins=40)
spread_centers = 0.5 * (spread_edges[:-1] + spread_edges[1:])
spread_width = float(spread_edges[1] - spread_edges[0])

fig_spread_dist = go.Figure()
for label, mask, color in [
    ("Netto-Spread > 0", pairs["net_spread_eur_per_mwh"] > 0, "#16a34a"),
    ("Netto-Spread ≤ 0", pairs["net_spread_eur_per_mwh"] <= 0, "#dc2626"),
]:
    sub = pairs.loc[mask]
    if sub.empty:
        continue
    counts, _ = np.histogram(
        sub["net_spread_eur_per_mwh"].values,
        bins=spread_edges,
        weights=sub["mwh"].values,
    )
    fig_spread_dist.add_trace(
        go.Bar(
            x=spread_centers,
            y=counts,
            width=spread_width,
            marker_color=color,
            opacity=0.7,
            name=label,
        )
    )
fig_spread_dist.add_vline(x=0, line_dash="dot", line_color="#1e293b")
fig_spread_dist.update_layout(
    title="Teil B — Verteilung Netto-Spread je MWh (nach Handel + Degradation)",
    xaxis_title="Netto-Spread EUR/MWh (Verkauf − Einkauf − Kosten)",
    yaxis_title="Gewichtete MWh",
    template="plotly_white",
    height=380,
    bargap=0.05,
    barmode="overlay",
)
fig_spread_dist.show()

# Timing: Preis-Rang im Liefertag vs. Spread-Beitrag (nur aktive Slots)
cf["forecast_eur_per_mwh"] = forecast_used.reindex(cf.index)
cf["delivery_day"] = cf.index.tz_convert(BERLIN).normalize()
active = (cf["charge_mw"] > EPS_MW) | (cf["discharge_mw"] > EPS_MW)
slots = cf.loc[active].copy()
slots["action"] = np.where(slots["discharge_mw"] > EPS_MW, "Entladen", "Laden")
slots["actual_rank_pct"] = slots.groupby("delivery_day")["price_eur_per_mwh"].rank(pct=True)
slots["slot_spread_eur"] = slots["net_revenue_eur"]  # Slot-P&L als Proxy

fig_timing = go.Figure()
for action, color, symbol in [
    ("Laden", CHARGE_COLOR, "triangle-down"),
    ("Entladen", DISCHARGE_COLOR, "triangle-up"),
]:
    sub = slots[slots["action"] == action]
    fig_timing.add_trace(
        go.Scatter(
            x=sub["actual_rank_pct"],
            y=sub["slot_spread_eur"],
            mode="markers",
            name=action,
            marker=dict(color=color, symbol=symbol, size=6, opacity=0.45),
            hovertemplate="%{x:.0%} Tagesrang<br>Slot-P&L: %{y:.0f} EUR<extra></extra>",
        )
    )
fig_timing.update_layout(
    title="Teil B — Timing: Preis-Rang im Liefertag vs. Slot-P&L",
    xaxis_title="Ist-Preis-Rang innerhalb Liefertag (0=günstig, 1=teuer)",
    yaxis_title="Nettoerlös EUR / Slot",
    template="plotly_white",
    height=400,
)
fig_timing.add_vline(x=0.5, line_dash="dot", line_color="#94a3b8")
fig_timing.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
fig_timing.show()

# %% [markdown]
# ## Dispatch-Übersicht

# %%
create_dispatch_plot(
    result,
    economics,
    title_suffix="[Naive Forecast Backtest]",
    forecast_prices=forecast_used,
).show()
