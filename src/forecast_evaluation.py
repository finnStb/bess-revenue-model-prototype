"""Gemeinsame Auswertung: Prognosefehler vs. Trading-Qualität (FIFO-Spreads, Plots)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import BERLIN


@dataclass(frozen=True)
class ArbitragePairStats:
    total_mwh: float
    n_lots: int
    avg_buy: float
    avg_sell: float
    avg_spread: float
    avg_net_spread: float
    pct_profitable: float
    slope: float
    intercept: float
    round_trip_cost: float


def _dt_for_row(dt_by_ts: pd.Series | np.ndarray, cashflow: pd.DataFrame, row_i: int, ts) -> float:
    """dt pro Cashflow-Zeile — positionsbasiert, robust bei doppelten Timestamps."""
    if isinstance(dt_by_ts, np.ndarray):
        return float(dt_by_ts[row_i])
    if len(dt_by_ts) == len(cashflow):
        return float(dt_by_ts.iloc[row_i])
    val = dt_by_ts.loc[ts]
    if isinstance(val, pd.Series):
        return float(val.iloc[0])
    return float(val)


def fifo_import_export_pairs(cashflow: pd.DataFrame, dt_by_ts: pd.Series, eps: float = 1e-6) -> pd.DataFrame:
    """FIFO: jede Entlade-MWh mit ältester Lade-MWh paaren."""
    queue: list[list] = []
    rows: list[dict] = []

    for row_i, (ts, row) in enumerate(cashflow.iterrows()):
        dt = _dt_for_row(dt_by_ts, cashflow, row_i, ts)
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


def arbitrage_pair_stats(
    pairs: pd.DataFrame,
    trading_fee_eur_per_mwh: float,
    degradation_cost_eur_per_mwh_throughput: float,
) -> ArbitragePairStats:
    fee = trading_fee_eur_per_mwh
    degr = degradation_cost_eur_per_mwh_throughput
    round_trip_cost = 2 * fee + 2 * degr

    work = pairs.copy()
    work["net_spread_eur_per_mwh"] = work["spread_eur_per_mwh"] - round_trip_cost
    work["profitable"] = work["net_spread_eur_per_mwh"] > 0

    total_mwh = float(work["mwh"].sum())
    w = work["mwh"].values
    slope, intercept = np.polyfit(work["buy_price_eur_per_mwh"], work["sell_price_eur_per_mwh"], w=w, deg=1)

    return ArbitragePairStats(
        total_mwh=total_mwh,
        n_lots=len(work),
        avg_buy=float(np.average(work["buy_price_eur_per_mwh"], weights=w)),
        avg_sell=float(np.average(work["sell_price_eur_per_mwh"], weights=w)),
        avg_spread=float(np.average(work["spread_eur_per_mwh"], weights=w)),
        avg_net_spread=float(np.average(work["net_spread_eur_per_mwh"], weights=w)),
        pct_profitable=100.0 * work.loc[work["profitable"], "mwh"].sum() / total_mwh if total_mwh else 0.0,
        slope=float(slope),
        intercept=float(intercept),
        round_trip_cost=round_trip_cost,
    )


def make_forecast_vs_actual_figure(
    actual: pd.Series,
    forecast: pd.Series,
    *,
    title: str,
    forecast_label: str,
    actual_color: str = "#2563eb",
    forecast_color: str = "#ea580c",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual.index,
            y=actual.values,
            mode="lines",
            name="Tatsächlicher DA-Preis",
            line=dict(color=actual_color, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast.index,
            y=forecast.values,
            mode="lines",
            name=forecast_label,
            line=dict(color=forecast_color, width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Zeit (Europe/Berlin)",
        yaxis_title="EUR/MWh",
        template="plotly_white",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    return fig


def make_forecast_error_diag_figure(
    actual: pd.Series,
    forecast: pd.Series,
    *,
    title: str = "Teil A — Rohfehler der Prognose",
    error_color: str = "#7c3aed",
    forecast_color: str = "#ea580c",
) -> go.Figure:
    error = forecast - actual
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Prognosefehler über Zeit", "Prognose vs. Ist (Scatter)"),
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Scatter(x=error.index, y=error.values, mode="lines", line=dict(color=error_color, width=1), showlegend=False),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=actual.values,
            y=forecast.values,
            mode="markers",
            marker=dict(color=forecast_color, size=5, opacity=0.55),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    lo = min(actual.min(), forecast.min())
    hi = max(actual.max(), forecast.max())
    fig.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#94a3b8", dash="dot"), name="Perfekte Prognose"),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Zeit", row=1, col=1)
    fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)
    fig.update_xaxes(title_text="Tatsächlich EUR/MWh", row=1, col=2)
    fig.update_yaxes(title_text="Prognose EUR/MWh", row=1, col=2)
    fig.update_layout(title=title, template="plotly_white", height=400, legend=dict(orientation="h", y=1.08))
    return fig


def make_arbitrage_joint_figure(
    pairs: pd.DataFrame,
    stats: ArbitragePairStats,
    *,
    charge_color: str = "#f59e0b",
    discharge_color: str = "#2563eb",
    colorbar: dict | None = None,
    title: str = "Teil B — Einkaufs- vs. Verkaufspreis je gepaarter MWh",
) -> go.Figure:
    buy_x = pairs["buy_price_eur_per_mwh"].values
    sell_y = pairs["sell_price_eur_per_mwh"].values
    mwh_w = pairs["mwh"].values

    buy_centers, buy_counts, buy_w = weighted_hist1d(buy_x, mwh_w)
    sell_centers, sell_counts, sell_w = weighted_hist1d(sell_y, mwh_w)
    h2d, x_centers, y_centers = weighted_hist2d(buy_x, sell_y, mwh_w)

    buy_min, buy_max = float(buy_x.min()), float(buy_x.max())
    sell_min, sell_max = float(sell_y.min()), float(sell_y.max())
    x_line = np.linspace(buy_min, buy_max, 100)
    y_reg = stats.slope * x_line + stats.intercept

    x_lo_brutto = max(buy_min, sell_min)
    x_hi_brutto = min(buy_max, sell_max)
    x_line_brutto = np.linspace(x_lo_brutto, x_hi_brutto, 100) if x_lo_brutto < x_hi_brutto else np.array([])
    y_line_brutto = x_line_brutto

    rtc = stats.round_trip_cost
    x_lo_netto = max(buy_min, sell_min - rtc)
    x_hi_netto = min(buy_max, sell_max - rtc)
    x_line_netto = np.linspace(x_lo_netto, x_hi_netto, 100) if x_lo_netto < x_hi_netto else np.array([])
    y_line_netto = x_line_netto + rtc

    fig = make_subplots(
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
    fig.add_trace(
        go.Bar(x=buy_centers, y=buy_counts, width=buy_w, marker_color=charge_color, opacity=0.85, showlegend=False),
        row=1,
        col=1,
    )
    cb = colorbar if colorbar is not None else dict(title="MWh", len=0.55, y=0.35)
    fig.add_trace(
        go.Heatmap(
            x=x_centers,
            y=y_centers,
            z=h2d,
            colorscale="Blues",
            showscale=True,
            colorbar=cb,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=sell_counts,
            y=sell_centers,
            orientation="h",
            width=sell_w,
            marker_color=discharge_color,
            opacity=0.85,
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=x_line, y=y_reg, mode="lines", name="Regression (gewichtet)", line=dict(color="#7c3aed", width=2)),
        row=2,
        col=1,
    )
    if len(x_line_brutto):
        fig.add_trace(
            go.Scatter(
                x=x_line_brutto,
                y=y_line_brutto,
                mode="lines",
                name="Break-even brutto",
                line=dict(color="#94a3b8", dash="dot"),
            ),
            row=2,
            col=1,
        )
    if len(x_line_netto):
        fig.add_trace(
            go.Scatter(
                x=x_line_netto,
                y=y_line_netto,
                mode="lines",
                name=f"Break-even netto (+{rtc:.1f} EUR/MWh)",
                line=dict(color="#dc2626", dash="dash"),
            ),
            row=2,
            col=1,
        )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=620,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(title_text="Einkaufspreis (Import) EUR/MWh", row=2, col=1)
    fig.update_yaxes(title_text="Verkaufspreis (Export) EUR/MWh", row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    return fig


def _spread_histogram_edges(
    spread_vals: np.ndarray,
    *,
    bin_width: float | None = None,
    n_bins: int = 40,
    zero_aligned: bool = False,
) -> np.ndarray:
    if bin_width is not None:
        if zero_aligned:
            lo = float(spread_vals.min())
            hi = float(spread_vals.max())
            n_lo = int(np.floor(min(lo, 0.0) / bin_width))
            n_hi = int(np.ceil(max(hi, 0.0) / bin_width))
            if n_hi <= n_lo:
                n_hi = n_lo + 1
            return np.arange(n_lo * bin_width, n_hi * bin_width + bin_width, bin_width)
        lo = float(np.floor(spread_vals.min() / bin_width) * bin_width)
        hi = float(np.ceil(spread_vals.max() / bin_width) * bin_width)
        if lo == hi:
            hi = lo + bin_width
        return np.arange(lo, hi + bin_width, bin_width)
    return np.histogram_bin_edges(spread_vals, bins=n_bins)


def make_spread_distribution_figure(
    pairs: pd.DataFrame,
    round_trip_cost: float,
    *,
    bin_width: float | None = None,
    zero_aligned_bins: bool = False,
    title: str = "Verteilung Netto-Spread je MWh",
) -> go.Figure:
    work = pairs.copy()
    work["net_spread_eur_per_mwh"] = work["spread_eur_per_mwh"] - round_trip_cost
    spread_vals = work["net_spread_eur_per_mwh"].values
    spread_edges = _spread_histogram_edges(
        spread_vals,
        bin_width=bin_width,
        zero_aligned=zero_aligned_bins,
    )
    spread_centers = 0.5 * (spread_edges[:-1] + spread_edges[1:])
    spread_width = float(spread_edges[1] - spread_edges[0])

    fig = go.Figure()
    for label, mask, color in [
        ("Netto-Spread > 0", work["net_spread_eur_per_mwh"] > 0, "#16a34a"),
        ("Netto-Spread ≤ 0", work["net_spread_eur_per_mwh"] <= 0, "#dc2626"),
    ]:
        sub = work.loc[mask]
        if sub.empty:
            continue
        counts, _ = np.histogram(
            sub["net_spread_eur_per_mwh"].values,
            bins=spread_edges,
            weights=sub["mwh"].values,
        )
        fig.add_trace(
            go.Bar(x=spread_centers, y=counts, width=spread_width, marker_color=color, opacity=0.7, name=label)
        )
    fig.add_vline(x=0, line_dash="dot", line_color="#1e293b")
    fig.update_layout(
        title=title,
        xaxis_title="Netto-Spread EUR/MWh",
        yaxis_title="Gewichtete MWh",
        template="plotly_white",
        height=380,
        bargap=0.05,
        barmode="overlay",
    )
    return fig


def make_spread_distribution_figure_fixed_bins(
    pairs: pd.DataFrame,
    round_trip_cost: float,
    *,
    bin_width: float = 20.0,
    title: str = "Verteilung Netto-Spread je MWh (20-EUR-Bins)",
) -> go.Figure:
    """Wie ``make_spread_distribution_figure``, aber mit festen EUR-Breiten statt auto-Bins."""
    return make_spread_distribution_figure(
        pairs,
        round_trip_cost,
        bin_width=bin_width,
        zero_aligned_bins=True,
        title=title,
    )


def make_timing_quality_figure(
    cashflow: pd.DataFrame,
    forecast_used: pd.Series,
    *,
    eps_mw: float = 0.01,
    charge_color: str = "#f59e0b",
    discharge_color: str = "#2563eb",
) -> go.Figure:
    cf = cashflow.copy()
    forecast_unique = forecast_used[~forecast_used.index.duplicated(keep="last")]
    cf["forecast_eur_per_mwh"] = forecast_unique.reindex(cf.index)
    cf["delivery_day"] = cf.index.tz_convert(BERLIN).normalize()
    active = (cf["charge_mw"] > eps_mw) | (cf["discharge_mw"] > eps_mw)
    slots = cf.loc[active].copy()
    slots["action"] = np.where(slots["discharge_mw"] > eps_mw, "Entladen", "Laden")
    slots["actual_rank_pct"] = slots.groupby("delivery_day")["price_eur_per_mwh"].rank(pct=True)
    slots["slot_spread_eur"] = slots["net_revenue_eur"]

    fig = go.Figure()
    for action, color, symbol in [
        ("Laden", charge_color, "triangle-down"),
        ("Entladen", discharge_color, "triangle-up"),
    ]:
        sub = slots[slots["action"] == action]
        fig.add_trace(
            go.Scatter(
                x=sub["actual_rank_pct"],
                y=sub["slot_spread_eur"],
                mode="markers",
                name=action,
                marker=dict(color=color, symbol=symbol, size=6, opacity=0.45),
            )
        )
    fig.update_layout(
        title="Teil B — Timing: Preis-Rang im Liefertag vs. Slot-P&L",
        xaxis_title="Ist-Preis-Rang innerhalb Liefertag (0=günstig, 1=teuer)",
        yaxis_title="Nettoerlös EUR / Slot",
        template="plotly_white",
        height=400,
    )
    fig.add_vline(x=0.5, line_dash="dot", line_color="#94a3b8")
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
    return fig
