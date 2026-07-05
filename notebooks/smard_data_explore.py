# %% [markdown]
# # SMARD-Daten erkunden (Preise + System-Forecasts)
#
# Stichprobenartige Plots für geladene SMARD-Daten (DE-LU).
# Datenquelle: Bundesnetzagentur SMARD, CC BY 4.0
#
# Download:
# ```text
# python scripts/download_smard_day_ahead.py
# ```

# %%
from __future__ import annotations

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

if "vscode" in pio.renderers:
    pio.renderers.default = "vscode"
elif "notebook" in pio.renderers:
    pio.renderers.default = "notebook"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BERLIN = ZoneInfo("Europe/Berlin")
CUTOFF = pd.Timestamp("2025-10-01", tz=BERLIN)

sys.path.insert(0, str(ROOT / "src"))
from data_loader import resolve_smard_price_csv_path  # noqa: E402

FORECAST_COLS = [
    "forecast_wind_offshore_mw",
    "forecast_wind_onshore_mw",
    "forecast_solar_mw",
    "forecast_load_mw",
    "forecast_residual_load_mw",
]
RENEWABLE_COLS = [
    "forecast_wind_offshore_mw",
    "forecast_wind_onshore_mw",
    "forecast_solar_mw",
]
LABELS = {
    "forecast_wind_offshore_mw": "Wind Offshore",
    "forecast_wind_onshore_mw": "Wind Onshore",
    "forecast_solar_mw": "PV",
    "forecast_load_mw": "Last",
    "forecast_residual_load_mw": "Residuallast",
    "price_eur_per_mwh": "Day-Ahead-Preis",
}

# %%
def load_smard_data(raw_dir: Path = RAW) -> tuple[pd.DataFrame, Path]:
    """Beste SMARD-Datei laden (nicht alphabetisch letzte Stichprobe)."""
    price_path = resolve_smard_price_csv_path(raw_dir, "auto")
    combined_path = raw_dir / price_path.name.replace("smard_day_ahead_", "smard_data_", 1)
    path = combined_path if combined_path.exists() else price_path

    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(BERLIN)
    df = df.set_index("timestamp").sort_index()
    return df, path


def time_of_day_hours(index: pd.DatetimeIndex) -> pd.Index:
    return index.hour + index.minute / 60


def intraday_profile(series: pd.Series, mask: pd.Series | None = None) -> pd.Series:
    subset = series[mask] if mask is not None else series
    if subset.empty:
        return pd.Series(dtype=float)
    return subset.groupby(time_of_day_hours(subset.index)).mean().sort_index()


def resolution_summary(index: pd.DatetimeIndex) -> str:
    if len(index) < 2:
        return "zu wenig Daten"
    median_min = index.to_series().diff().median().total_seconds() / 60
    if median_min >= 55:
        return f"überwiegend stündlich (~{median_min:.0f} min)"
    if 14 <= median_min <= 16:
        return "15-min"
    return f"gemischt (~{median_min:.0f} min median)"


def pick_representative_week(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Woche mit den meisten Datenpunkten (robust bei Lücken)."""
    counts = df.resample("W-MON").size()
    if counts.empty:
        raise ValueError("Keine Daten für Wochenauswahl.")
    week_start = counts.idxmax()
    week_end = week_start + pd.Timedelta(days=6, hours=23, minutes=45)
    return week_start, df.loc[week_start:week_end]


def months_present(index: pd.DatetimeIndex) -> set[int]:
    return set(index.month.unique())


def pick_uniform_resolution_slice(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp = CUTOFF,
) -> tuple[pd.DataFrame, str]:
    """
    Längeren homogenen Zeitraum wählen — entweder nur 1h (vor Stichtag) oder nur 15-min (ab Stichtag).
    Tagesprofile und Slot-Korrelationen dürfen die Auflösungen nicht mischen.
    """
    pre = frame.loc[frame.index < cutoff]
    post = frame.loc[frame.index >= cutoff]

    def span_days(slice_df: pd.DataFrame) -> int:
        if len(slice_df) < 2:
            return -1
        return (slice_df.index.max() - slice_df.index.min()).days

    pre_days = span_days(pre)
    post_days = span_days(post)

    if pre_days >= post_days and pre_days >= 0:
        return pre, "stündlich (vor 01.10.2025)"
    if post_days >= 0:
        return post, "15-min (ab 01.10.2025)"
    if len(pre):
        return pre, "stündlich (vor 01.10.2025)"
    return frame, "gesamt"


df, data_path = load_smard_data()
print(f"Quelle: {data_path.name}")
print(f"Zeitraum: {df.index.min()} -> {df.index.max()}")
print(f"Punkte: {len(df):,} | Auflösung: {resolution_summary(df.index)}")
print(f"Spalten: {', '.join(df.columns)}")

df_uniform, uniform_res_label = pick_uniform_resolution_slice(df)
print(
    f"Homogener Plot-Zeitraum ({uniform_res_label}): "
    f"{df_uniform.index.min().date()} -> {df_uniform.index.max().date()} "
    f"({len(df_uniform):,} Punkte)"
)

prices = df["price_eur_per_mwh"] if "price_eur_per_mwh" in df.columns else None
prices_uniform = (
    df_uniform["price_eur_per_mwh"] if "price_eur_per_mwh" in df_uniform.columns else None
)
has_forecasts = all(c in df.columns for c in FORECAST_COLS)
span_days = (df.index.max() - df.index.min()).days
months_in_data = months_present(df.index)
months_in_uniform = months_present(df_uniform.index)

# %% [markdown]
# ## 1. Datenqualität & Auflösung (Stichtag 01.10.2025)
#
# Ab Liefertag 01.10.2025: echte 15-min-Slots. Davor: stündlich.

# %%
if prices is not None:
    daily_counts = prices.resample("D").size()
    pre = daily_counts[daily_counts.index < CUTOFF]
    post = daily_counts[daily_counts.index >= CUTOFF]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_counts.index,
            y=daily_counts.values,
            mode="lines",
            name="Slots/Tag",
            line=dict(color="#0f766e"),
        )
    )
    if CUTOFF >= daily_counts.index.min() and CUTOFF <= daily_counts.index.max():
        fig.add_vline(
            x=CUTOFF,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text="01.10.2025",
        )
    fig.update_layout(
        title="Datenpunkte pro Tag (erkennt stündlich vs. 15-min)",
        yaxis_title="Anzahl Slots",
        template="plotly_white",
        height=400,
    )
    fig.show()

    if len(pre) and len(post):
        print(
            f"Vor Stichtag: median {pre.median():.0f} Slots/Tag | "
            f"ab Stichtag: median {post.median():.0f} Slots/Tag"
        )
    elif span_days < 30:
        print("Kurzer Datensatz — Auflösungsplot trotzdem prüfen.")

    if CUTOFF >= df.index.min() and CUTOFF <= df.index.max():
        window = df.loc["2025-09-29":"2025-10-03"]
        if not window.empty and "price_eur_per_mwh" in window.columns:
            cut_fig = go.Figure()
            cut_fig.add_trace(
                go.Scatter(
                    x=window.index,
                    y=window["price_eur_per_mwh"],
                    mode="lines+markers",
                    name="Preis",
                    marker=dict(size=4),
                )
            )
            cut_fig.add_vline(x=CUTOFF, line_dash="dash", line_color="#dc2626", annotation_text="01.10.2025")
            cut_fig.update_layout(
                title="Stichtag: Preise um 01.10.2025",
                yaxis_title="EUR/MWh",
                template="plotly_white",
                height=400,
            )
            cut_fig.show()

# %% [markdown]
# ## 2. Day-Ahead-Preise — Zeitreihe & Verteilung

# %%
if prices is not None:
    # Letzte 30 Tage (oder gesamter Datensatz wenn kürzer)
    tail_days = min(30, max(span_days, 1))
    tail_start = df.index.max() - pd.Timedelta(days=tail_days)
    recent = prices.loc[tail_start:]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent.values,
            mode="lines",
            name="Preis",
            line=dict(color="#2563eb", width=1),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Day-Ahead-Preis — letzte {tail_days} Tage im Datensatz",
        yaxis_title="EUR/MWh",
        template="plotly_white",
        height=420,
    )
    fig.show()

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=prices.values, nbinsx=60, marker_color="#7c3aed", name="Häufigkeit"))
    fig_hist.update_layout(
        title="Verteilung aller Preise",
        xaxis_title="EUR/MWh",
        yaxis_title="Anzahl Slots",
        template="plotly_white",
        height=380,
    )
    fig_hist.show()
    print(f"Negativpreis-Anteil: {(prices < 0).mean() * 100:.1f}%")

# %% [markdown]
# ## 3. Monatsüberblick (nur bei ≥ 3 Monaten Daten)

# %%
if prices is not None and span_days >= 90:
    monthly = prices.resample("MS").mean()
    neg_share = prices.resample("MS").apply(lambda s: (s < 0).mean() * 100)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=monthly.index, y=monthly.values, name="Ø Preis", marker_color="#2563eb"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=neg_share.index,
            y=neg_share.values,
            name="Negativpreis %",
            mode="lines+markers",
            line=dict(color="#dc2626"),
        ),
        secondary_y=True,
    )
    fig.update_layout(title="Monatsmittel & Negativpreis-Anteil", template="plotly_white", height=450)
    fig.update_yaxes(title_text="EUR/MWh", secondary_y=False)
    fig.update_yaxes(title_text="% negative Slots", secondary_y=True)
    fig.show()
else:
    print("Monatsplot übersprungen — Datensatz kürzer als ~3 Monate.")

# %% [markdown]
# ## 4. Tagesprofile (Preis)
#
# Nur ein homogener Auflösungsblock (1h **oder** 15-min) — der längere der beiden.

# %%
if prices_uniform is not None:
    fig = go.Figure()
    season_specs = [
        ([6, 7, 8], "Sommer (JJA)", "#f59e0b"),
        ([12, 1, 2], "Winter (DJF)", "#1d4ed8"),
    ]
    plotted = 0
    for months, label, color in season_specs:
        if len(months_in_uniform & set(months)) >= 2:
            mask = prices_uniform.index.month.isin(months)
            prof = intraday_profile(prices_uniform, mask)
            fig.add_trace(go.Scatter(x=prof.index, y=prof.values, name=label, line=dict(color=color)))
            plotted += 1

    if plotted == 0:
        prof = intraday_profile(prices_uniform)
        fig.add_trace(go.Scatter(x=prof.index, y=prof.values, name="Gesamt", line=dict(color="#2563eb")))

    fig.update_layout(
        title=f"Durchschnittliches Preis-Tagesprofil — {uniform_res_label}",
        xaxis_title="Stunde (Berlin)",
        yaxis_title="EUR/MWh",
        template="plotly_white",
        height=420,
    )
    fig.show()

# %% [markdown]
# ## 5. System-Forecasts (Day-Ahead-Prognose ÜNB)
#
# Hinweis: typ. Veröffentlichung ~18:00 D-1 — Proxy-Features, nicht strikt kausal für Gate Closure ~12:00.

# %%
if not has_forecasts:
    print("Keine Forecast-Spalten — bitte `python scripts/download_smard_day_ahead.py` ausführen.")
else:
    df["renewable_forecast_mw"] = df[RENEWABLE_COLS].sum(axis=1)
    week_start, week_df = pick_representative_week(df)
    print(f"Stichproben-Woche: {week_start.date()} ({len(week_df)} Punkte)")

    # 5a — EE-Stapel + Preis (eigene Panels, gleiche Zeitachse)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Erneuerbare Prognose (MW)", "Last & Residuallast (MW)", "Day-Ahead-Preis (EUR/MWh)"),
        row_heights=[0.35, 0.35, 0.3],
    )
    fig.add_trace(
        go.Scatter(x=week_df.index, y=week_df["forecast_wind_onshore_mw"], name="Wind Onshore", stackgroup="ee", line=dict(width=0.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=week_df.index, y=week_df["forecast_wind_offshore_mw"], name="Wind Offshore", stackgroup="ee", line=dict(width=0.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=week_df.index, y=week_df["forecast_solar_mw"], name="PV", stackgroup="ee", line=dict(width=0.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=week_df.index, y=week_df["forecast_load_mw"], name="Last", line=dict(color="#64748b")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=week_df.index, y=week_df["forecast_residual_load_mw"], name="Residuallast", line=dict(color="#dc2626")),
        row=2,
        col=1,
    )
    if prices is not None:
        fig.add_trace(
            go.Scatter(x=week_df.index, y=week_df["price_eur_per_mwh"], name="Preis", line=dict(color="#111827")),
            row=3,
            col=1,
        )
    fig.update_layout(
        title=f"Stichproben-Woche ab {week_start.date()}",
        template="plotly_white",
        height=700,
        legend=dict(orientation="h", y=1.05),
    )
    fig.update_yaxes(title_text="MW", row=1, col=1)
    fig.update_yaxes(title_text="MW", row=2, col=1)
    fig.update_yaxes(title_text="EUR/MWh", row=3, col=1)
    fig.show()

    # 5b — Intraday-Profile (homogene Auflösung, längerer Block)
    fig_prof = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("EE-Prognose", "Last & Residuallast"))
    summer_months = {6, 7, 8}
    profile_mask = (
        df_uniform.index.month.isin(summer_months)
        if len(months_in_uniform & summer_months) >= 2
        else None
    )
    profile_label = "Sommer" if profile_mask is not None else "Gesamt"

    for col, color in zip(RENEWABLE_COLS, ["#0ea5e9", "#0369a1", "#f59e0b"]):
        prof = intraday_profile(df_uniform[col], profile_mask)
        fig_prof.add_trace(
            go.Scatter(x=prof.index, y=prof.values, name=LABELS[col], line=dict(color=color)),
            row=1,
            col=1,
        )
    for col, color in [("forecast_load_mw", "#64748b"), ("forecast_residual_load_mw", "#dc2626")]:
        prof = intraday_profile(df_uniform[col], profile_mask)
        fig_prof.add_trace(
            go.Scatter(x=prof.index, y=prof.values, name=LABELS[col], line=dict(color=color)),
            row=2,
            col=1,
        )
    fig_prof.update_layout(
        title=f"Durchschnittliches Forecast-Tagesprofil ({profile_label}) — {uniform_res_label}",
        template="plotly_white",
        height=560,
    )
    fig_prof.update_xaxes(title_text="Stunde (Berlin)", row=2, col=1)
    fig_prof.show()

    # 5c — Residuallast vs. Preis (homogene Auflösung)
    if prices_uniform is not None:
        pair = df_uniform[["forecast_residual_load_mw", "price_eur_per_mwh"]].dropna()
        x = pair["forecast_residual_load_mw"].to_numpy()
        y = pair["price_eur_per_mwh"].to_numpy()
        x_bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 40)
        y_bins = np.linspace(np.percentile(y, 1), np.percentile(y, 99), 40)
        hist, x_edges, y_edges = np.histogram2d(x, y, bins=[x_bins, y_bins])
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2
        y_centers = (y_edges[:-1] + y_edges[1:]) / 2

        dens_fig = go.Figure(
            data=go.Heatmap(
                x=x_centers,
                y=y_centers,
                z=hist.T,
                colorscale="Viridis",
                colorbar_title="Anzahl",
            )
        )
        dens_fig.update_layout(
            title=f"Residuallast-Prognose vs. Day-Ahead-Preis — {uniform_res_label}",
            xaxis_title="Residuallast MW",
            yaxis_title="Preis EUR/MWh",
            template="plotly_white",
            height=480,
        )
        dens_fig.show()
        print(f"Pearson Korrelation Residuallast ↔ Preis ({uniform_res_label}): {pair.corr().iloc[0, 1]:.3f}")

    # 5d — Monatliche Zusammenhänge (bei langem Datensatz)
    if prices is not None and span_days >= 90:
        monthly = df.resample("MS").mean(numeric_only=True)
        monthly["renewable_forecast_mw"] = monthly[RENEWABLE_COLS].sum(axis=1)

        fig_m = make_subplots(specs=[[{"secondary_y": True}]])
        fig_m.add_trace(
            go.Bar(x=monthly.index, y=monthly["renewable_forecast_mw"], name="Ø EE-Prognose MW", marker_color="#16a34a"),
            secondary_y=False,
        )
        fig_m.add_trace(
            go.Scatter(
                x=monthly.index,
                y=monthly["price_eur_per_mwh"],
                name="Ø Preis",
                mode="lines+markers",
                line=dict(color="#2563eb"),
            ),
            secondary_y=True,
        )
        fig_m.update_layout(
            title="Monatsmittel: EE-Prognose vs. Day-Ahead-Preis",
            template="plotly_white",
            height=450,
        )
        fig_m.update_yaxes(title_text="MW", secondary_y=False)
        fig_m.update_yaxes(title_text="EUR/MWh", secondary_y=True)
        fig_m.show()
