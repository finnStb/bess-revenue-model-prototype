# %% [markdown]
# # Oracle Upper Bound — BESS Dispatch Exploration
#
# **⚠️ Perfect-Foresight-Benchmark — keine realistische Handelsstrategie**
#
# Dieses Notebook optimiert auf **historische SMARD Day-Ahead-Preise**, als ob alle
# finalen Preise **vor** der Auktion bekannt wären. Das Ergebnis ist eine **obere
# Schranke** für das technische Arbitragepotenzial — nicht der erreichbare Live-Erlös.
#
# | Was wir tun | Was es bedeutet |
# |---|---|
# | SMARD-Preise = realisierte DA-Clearingpreise | Abrechnungswahrheit (ex post) |
# | Optimierung auf gesamte Preisreihe | Perfect Foresight (unrealistisch) |
# | Handel zum Clearingpreis | Keine Gebotskurve, kein Auktionsrisiko |
#
# Später: `naive_forecast_backtest` für kausale Varianten.
# **Price-Taker:** alle Modi optimieren MW, keine Gebote — Clearing zum DA-Preis angenommen.
# Siehe `agent_memory/knowledge/backtesting_modes.md` und `configs/default.yaml` + `case_config.with_oracle_upper_bound`.

# %%
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from case_config import load_case_config, with_oracle_upper_bound
from data_loader import (
    DE_LU_DAY_AHEAD_QH_DELIVERY_START,
    ORACLE_UPPER_BOUND_MODE,
    load_prices,
    print_simulation_mode_banner,
)
from economics import calculate_revenue
from model import build_model
from plots import create_dispatch_plot
from solver import solve

import plotly.graph_objects as go
import plotly.io as pio

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

ORACLE_BANNER = """
======================================================================
  ORACLE UPPER BOUND — Perfect Foresight (nicht live handelbar)
  Optimierung auf realisierte DA-Preise als ob vorab bekannt.
  Ergebnis = theoretisches Maximum, keine Prognose des Real-Erlöses.
  Annahme: Price-Taker — alle optimierten MW clearen zum Clearingpreis.
======================================================================
"""
print(ORACLE_BANNER)

# %% [markdown]
# ## Einstellungen
#
# Config: `configs/default.yaml` (Anlagefall) + Oracle-Laufmodus im Code
# Kurzer Zeitraum empfohlen für schnelle MILP-Läufe im Notebook.

# %%
DATA_SOURCE = "smard"  # "smard" | "synthetic"
SIM_START = "2025-08-01"
SIM_END = "2025-09-30"
CASE_CONFIG_PATH = ROOT / "configs" / "default.yaml"


base_config = with_oracle_upper_bound(load_case_config(CASE_CONFIG_PATH))
print_simulation_mode_banner(base_config)
sim = base_config.simulation

if sim.mode != ORACLE_UPPER_BOUND_MODE:
    print(f"WARNUNG: Erwartet mode={ORACLE_UPPER_BOUND_MODE!r}, got {sim.mode!r}")

if DATA_SOURCE == "smard":
    config = replace(
        base_config,
        simulation=replace(
            sim,
            data_source="csv",
            price_csv="auto",
            start=SIM_START,
            end=SIM_END,
            timestep_hours="auto",
        ),
    )
    print("Daten: SMARD (price_csv=auto)")
elif DATA_SOURCE == "synthetic":
    config = replace(
        base_config,
        simulation=replace(sim, start=SIM_START, end=SIM_END, data_source="synthetic"),
    )
    print("Daten: synthetisch (ebenfalls Oracle — nur für Modelltests)")
else:
    raise ValueError('DATA_SOURCE muss "smard" oder "synthetic" sein')

print(f"Zeitraum: {config.simulation.start} -> {config.simulation.end}")
print(f"Modus: {config.simulation.mode} | decision_timing: {config.simulation.decision_timing}")

# %%
price_data = load_prices(config, ROOT / "data")
prices = price_data.prices

print(f"Schritte: {len(prices):,} | Auflösung: {price_data.resolution_summary}")
print(f"Preis EUR/MWh: min={prices.min():.2f}, max={prices.max():.2f}, Ø={prices.mean():.2f}")
print(f"Kosten: Handel {config.costs.trading_fee_eur_per_mwh} | Degradation {config.costs.degradation_cost_eur_per_mwh_throughput} EUR/MWh")
print(f"Zyklischer SoC: {config.battery.cyclic_soc}")
if prices.index.min() < DE_LU_DAY_AHEAD_QH_DELIVERY_START < prices.index.max():
    print("Hinweis: Zeitraum überspannt 01.10.2025 — gemischte Schrittweiten.")

# %%
fig = go.Figure()
fig.add_trace(go.Scatter(x=prices.index, y=prices.values, mode="lines", name="Preis"))
fig.update_layout(
    title=f"[Oracle] Day-Ahead-Preise — {DATA_SOURCE}, {price_data.resolution_summary}",
    xaxis_title="Zeit (Europe/Berlin)",
    yaxis_title="EUR/MWh",
    template="plotly_white",
    height=400,
)
fig.show()

# %%
dispatch = build_model(prices, config, dt_hours=price_data.dt_hours)
result = solve(dispatch)
economics = calculate_revenue(result, config)

print(f"Status: {result.status}")
print(f"--- Oracle Upper Bound (nicht Real-Erlös) ---")
print(f"Nettoerlös: {economics.net_revenue_eur:,.0f} EUR")
print(f"Vollzyklen: {economics.full_equivalent_cycles:.2f}")
print(f"Negativpreis-Anteil: {economics.negative_price_share_pct:.1f} %")
print(f"Erlös/MW/Jahr (hochgerechnet): {economics.revenue_per_mw_per_year_eur:,.0f} EUR/MW/a")

# %%
create_dispatch_plot(result, economics, title_suffix="[Oracle Upper Bound]").show()
