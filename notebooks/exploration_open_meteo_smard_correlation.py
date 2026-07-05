# %% [markdown]
# # Open-Meteo previous_day2 vs. SMARD Ist-Erzeugung
#
# **Schritt 4:** Kausale Wetter-Proxies (48 h Lead Time) vs. realisierte PV-/Wind-**Leistung** (MW).
#
# ## Wind: getrennte Onshore/Offshore-Proxies
#
# Nationale Wind-MW ist **nicht** eine Funktion eines gemischten Küsten-Index. Deshalb:
#
# | Index | Anker | SMARD-Ziel |
# |---|---|---|
# | `pv_ghi_idx` | 5× Süd/Ost | `actual_solar_mw` |
# | `wind_onshore_speed_idx` / `wind_onshore_power_proxy_idx` | Husum, Emden, Rostock | `actual_wind_onshore_mw` |
# | `wind_offshore_speed_idx` / `wind_offshore_power_proxy_idx` | Helgoland, Cuxhaven | `actual_wind_offshore_mw` |
#
# **v³ pro Anker, dann gewichtet:** `Σ wᵢ·vᵢ³` — nicht `(Σ wᵢ·vᵢ)³`.
#
# Nach Index-Update ohne API-Redownload: Zelle „Index neu berechnen“ ausführen.

# %%
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import BERLIN  # noqa: E402
from open_meteo_de_weather_index import (  # noqa: E402
    DE_WEATHER_ANCHORS,
    load_de_weather_index,
    rebuild_de_index_parquet,
)
from price_forecast_features import slice_hourly_regime  # noqa: E402
from smard_generation import load_smard_actual_generation  # noqa: E402

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

DATA_DIR = ROOT / "data"
PV_COLOR = "#f59e0b"
WIND_ONSHORE_COLOR = "#2563eb"
WIND_OFFSHORE_COLOR = "#7c3aed"
WIND_PROXY_COLOR = "#0f766e"

# %% [markdown]
# ## Index neu berechnen (ohne Open-Meteo-Redownload)
#
# Einmal ausführen, wenn sich die Aggregationslogik geändert hat.

# %%
rebuild_de_index_parquet(DATA_DIR)
print("DE-Index aus locations.parquet neu geschrieben.")

# %% [markdown]
# ## Ankerpunkte & Gewichte

# %%
anchors_df = pd.DataFrame(
    [
        {
            "name": a.name,
            "lat": a.lat,
            "lon": a.lon,
            "pv_weight": a.pv_weight,
            "wind_onshore_weight": a.wind_onshore_weight,
            "wind_offshore_weight": a.wind_offshore_weight,
        }
        for a in DE_WEATHER_ANCHORS
    ]
)
print(anchors_df.to_string(index=False))
print(f"\nPV-Summe:            {anchors_df['pv_weight'].sum():.2f}")
print(f"Onshore-Wind-Summe:  {anchors_df['wind_onshore_weight'].sum():.2f}")
print(f"Offshore-Wind-Summe: {anchors_df['wind_offshore_weight'].sum():.2f}")

# %% [markdown]
# ## Daten laden & zusammenführen

# %%
weather = load_de_weather_index(DATA_DIR)
generation = load_smard_actual_generation(DATA_DIR)
generation = slice_hourly_regime(generation)
generation["actual_wind_total_mw"] = (
    generation["actual_wind_onshore_mw"] + generation["actual_wind_offshore_mw"]
)

merged = weather.join(generation, how="inner").dropna()
print(f"Wetter-Stunden:     {len(weather):,}")
print(f"SMARD-Stunden:      {len(generation):,}")
print(f"Überlappung:        {len(merged):,}")
print(f"Zeitraum:           {merged.index.min()} -> {merged.index.max()}")

# %% [markdown]
# ## Korrelation — Übersicht (alt: gemischter Wind-Index)

# %%
def corr_row(x: pd.Series, y: pd.Series, label_x: str, label_y: str) -> dict:
    mask = x.notna() & y.notna()
    xv, yv = x.loc[mask], y.loc[mask]
    return {
        "feature": label_x,
        "target": label_y,
        "n": int(mask.sum()),
        "pearson": float(stats.pearsonr(xv, yv).statistic),
        "spearman": float(stats.spearmanr(xv, yv).statistic),
    }


legacy_rows = [
    corr_row(merged["pv_ghi_idx"], merged["actual_solar_mw"], "pv_ghi_idx", "actual_solar_mw"),
    corr_row(merged["wind_speed_idx"], merged["actual_wind_total_mw"], "wind_speed_idx (mix)", "wind_total"),
    corr_row(merged["wind_power_proxy_idx"], merged["actual_wind_total_mw"], "wind_power_proxy (mix)", "wind_total"),
]
print("--- Gemischter Wind-Index (Legacy) ---")
print(pd.DataFrame(legacy_rows).to_string(index=False, float_format=lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)))

# %% [markdown]
# ## Korrelation — getrennt Onshore / Offshore (neu)

# %%
split_rows = [
    corr_row(merged["pv_ghi_idx"], merged["actual_solar_mw"], "pv_ghi_idx", "actual_solar_mw"),
    corr_row(
        merged["wind_onshore_speed_idx"],
        merged["actual_wind_onshore_mw"],
        "onshore_speed (linear)",
        "actual_wind_onshore_mw",
    ),
    corr_row(
        merged["wind_onshore_power_proxy_idx"],
        merged["actual_wind_onshore_mw"],
        "onshore_power (Σw·v³)",
        "actual_wind_onshore_mw",
    ),
    corr_row(
        merged["wind_offshore_speed_idx"],
        merged["actual_wind_offshore_mw"],
        "offshore_speed (linear)",
        "actual_wind_offshore_mw",
    ),
    corr_row(
        merged["wind_offshore_power_proxy_idx"],
        merged["actual_wind_offshore_mw"],
        "offshore_power (Σw·v³)",
        "actual_wind_offshore_mw",
    ),
    corr_row(
        merged["wind_onshore_power_proxy_idx"] + merged["wind_offshore_power_proxy_idx"],
        merged["actual_wind_total_mw"],
        "on+offshore_power Summe",
        "actual_wind_total_mw",
    ),
]
split_corr = pd.DataFrame(split_rows)
print("--- Getrennte Proxies ---")
print(split_corr.to_string(index=False, float_format=lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)))

# %% [markdown]
# ## Scatter: PV

# %%
sample = merged.iloc[:: max(1, len(merged) // 8000)]
fig_pv = go.Figure()
fig_pv.add_trace(
    go.Scatter(
        x=sample["pv_ghi_idx"],
        y=sample["actual_solar_mw"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=PV_COLOR),
    )
)
fig_pv.update_layout(
    title="PV: pv_ghi_idx vs. actual_solar_mw",
    xaxis_title="pv_ghi_idx (W/m²)",
    yaxis_title="actual_solar_mw",
    template="plotly_white",
    height=420,
)
fig_pv.show()

# %% [markdown]
# ## Scatter: Wind Onshore — linear vs. Σw·v³

# %%
fig_os = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Onshore linear (m/s)", "Onshore Σw·v³"),
)
fig_os.add_trace(
    go.Scatter(
        x=sample["wind_onshore_speed_idx"],
        y=sample["actual_wind_onshore_mw"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=WIND_ONSHORE_COLOR),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig_os.add_trace(
    go.Scatter(
        x=sample["wind_onshore_power_proxy_idx"],
        y=sample["actual_wind_onshore_mw"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=WIND_PROXY_COLOR),
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig_os.update_yaxes(title_text="actual_wind_onshore_mw", row=1, col=1)
fig_os.update_yaxes(title_text="actual_wind_onshore_mw", row=1, col=2)
fig_os.update_layout(title="Wind Onshore — Proxy vs. Ist-MW", template="plotly_white", height=420)
fig_os.show()

# %% [markdown]
# ## Scatter: Wind Offshore — linear vs. Σw·v³

# %%
fig_off = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Offshore linear (m/s)", "Offshore Σw·v³"),
)
fig_off.add_trace(
    go.Scatter(
        x=sample["wind_offshore_speed_idx"],
        y=sample["actual_wind_offshore_mw"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=WIND_OFFSHORE_COLOR),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig_off.add_trace(
    go.Scatter(
        x=sample["wind_offshore_power_proxy_idx"],
        y=sample["actual_wind_offshore_mw"],
        mode="markers",
        marker=dict(size=4, opacity=0.25, color=WIND_PROXY_COLOR),
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig_off.update_yaxes(title_text="actual_wind_offshore_mw", row=1, col=1)
fig_off.update_yaxes(title_text="actual_wind_offshore_mw", row=1, col=2)
fig_off.update_layout(title="Wind Offshore — Proxy vs. Ist-MW", template="plotly_white", height=420)
fig_off.show()

# %% [markdown]
# ## Zeitreihe (2 Wochen, normalisiert) — getrennt Onshore/Offshore

# %%
two_week_start = merged.index.min() + pd.Timedelta(days=30)
two_week_end = two_week_start + pd.Timedelta(days=14)
win = merged.loc[(merged.index >= two_week_start) & (merged.index <= two_week_end)].copy()


def norm01(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


fig_ts = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("PV", "Wind Onshore / Offshore"))
fig_ts.add_trace(
    go.Scatter(x=win.index, y=norm01(win["pv_ghi_idx"]), name="pv_ghi_idx", line=dict(color=PV_COLOR)),
    row=1,
    col=1,
)
fig_ts.add_trace(
    go.Scatter(x=win.index, y=norm01(win["actual_solar_mw"]), name="actual_solar", line=dict(color="#dc2626")),
    row=1,
    col=1,
)
fig_ts.add_trace(
    go.Scatter(
        x=win.index,
        y=norm01(win["wind_onshore_power_proxy_idx"]),
        name="onshore_proxy",
        line=dict(color=WIND_ONSHORE_COLOR),
    ),
    row=2,
    col=1,
)
fig_ts.add_trace(
    go.Scatter(
        x=win.index,
        y=norm01(win["actual_wind_onshore_mw"]),
        name="actual_onshore",
        line=dict(color=WIND_ONSHORE_COLOR, dash="dash"),
    ),
    row=2,
    col=1,
)
fig_ts.add_trace(
    go.Scatter(
        x=win.index,
        y=norm01(win["wind_offshore_power_proxy_idx"]),
        name="offshore_proxy",
        line=dict(color=WIND_OFFSHORE_COLOR),
    ),
    row=2,
    col=1,
)
fig_ts.add_trace(
    go.Scatter(
        x=win.index,
        y=norm01(win["actual_wind_offshore_mw"]),
        name="actual_offshore",
        line=dict(color=WIND_OFFSHORE_COLOR, dash="dash"),
    ),
    row=2,
    col=1,
)
fig_ts.update_layout(
    title=f"2 Wochen normalisiert — {two_week_start.date()} bis {two_week_end.date()}",
    template="plotly_white",
    height=560,
    hovermode="x unified",
)
fig_ts.show()

# %% [markdown]
# ## Tagesmittel — getrennte Proxies

# %%
daily = merged.resample("D").mean(numeric_only=True)
daily_rows = [
    corr_row(daily["pv_ghi_idx"], daily["actual_solar_mw"], "pv_ghi_idx", "actual_solar_mw"),
    corr_row(
        daily["wind_onshore_speed_idx"],
        daily["actual_wind_onshore_mw"],
        "onshore_speed",
        "actual_wind_onshore_mw",
    ),
    corr_row(
        daily["wind_onshore_power_proxy_idx"],
        daily["actual_wind_onshore_mw"],
        "onshore_power",
        "actual_wind_onshore_mw",
    ),
    corr_row(
        daily["wind_offshore_speed_idx"],
        daily["actual_wind_offshore_mw"],
        "offshore_speed",
        "actual_wind_offshore_mw",
    ),
    corr_row(
        daily["wind_offshore_power_proxy_idx"],
        daily["actual_wind_offshore_mw"],
        "offshore_power",
        "actual_wind_offshore_mw",
    ),
]
print("--- Tagesmittel (getrennt) ---")
print(pd.DataFrame(daily_rows).to_string(index=False, float_format=lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)))
