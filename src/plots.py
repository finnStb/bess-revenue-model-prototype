"""Visualisierungen — nur Plotten, keine Modelllogik."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from economics import EconomicsResult
from solver import DispatchResult


def create_dispatch_plot(
    result: DispatchResult,
    economics: EconomicsResult,
    title_suffix: str = "",
    forecast_prices: pd.Series | None = None,
) -> go.Figure:
    """Preis, SoC, Laden/Entladen und kumulierter Cashflow."""
    cashflow = economics.cashflow
    soc = result.soc_mwh[~result.soc_mwh.index.duplicated(keep="last")]
    soc = soc.reindex(cashflow.index, method="ffill")

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Day-Ahead-Preis", "State of Charge", "Laden / Entladen", "Kumulierter Nettoerlös"),
    )

    fig.add_trace(
        go.Scatter(x=cashflow.index, y=cashflow["price_eur_per_mwh"], name="Preis (Abrechnung)", line=dict(color="#2563eb")),
        row=1,
        col=1,
    )
    if forecast_prices is not None:
        aligned = forecast_prices.reindex(cashflow.index)
        fig.add_trace(
            go.Scatter(
                x=aligned.index,
                y=aligned.values,
                name="Prognose (Optimierung)",
                line=dict(color="#93c5fd", dash="dash"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(x=soc.index, y=soc.values, name="SoC", line=dict(color="#16a34a"), fill="tozeroy"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=cashflow.index, y=cashflow["charge_mw"], name="Laden", marker_color="#f59e0b"),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=cashflow.index, y=-cashflow["discharge_mw"], name="Entladen", marker_color="#dc2626"),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cashflow.index,
            y=cashflow["net_revenue_eur"].cumsum(),
            name="Kum. Erlös",
            line=dict(color="#7c3aed"),
        ),
        row=4,
        col=1,
    )

    title = "BESS Day-Ahead Dispatch"
    if title_suffix:
        title = f"{title} {title_suffix}"
    fig.update_layout(
        height=900,
        title=title,
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)
    fig.update_yaxes(title_text="MWh", row=2, col=1)
    fig.update_yaxes(title_text="MW", row=3, col=1)
    fig.update_yaxes(title_text="EUR", row=4, col=1)

    return fig


def save_results(
    result: DispatchResult,
    economics: EconomicsResult,
    output_dir: Path,
    fig: go.Figure | None = None,
    config=None,
    price_data=None,
) -> None:
    """Tabellen und optional Plot in results/ speichern."""
    output_dir.mkdir(parents=True, exist_ok=True)

    economics.cashflow.to_csv(output_dir / "dispatch_timeseries.csv")
    result.soc_mwh.to_csv(output_dir / "soc_timeseries.csv", header=True)

    summary = {
        "objective_eur": result.objective_eur,
        "gross_revenue_eur": economics.gross_revenue_eur,
        "trading_costs_eur": economics.trading_costs_eur,
        "degradation_costs_eur": economics.degradation_costs_eur,
        "net_revenue_eur": economics.net_revenue_eur,
        "full_equivalent_cycles": economics.full_equivalent_cycles,
        "negative_price_hours": economics.negative_price_hours,
        "negative_price_share_pct": economics.negative_price_share_pct,
        "avg_price_eur_per_mwh": economics.avg_price_eur_per_mwh,
        "revenue_per_mw_per_year_eur": economics.revenue_per_mw_per_year_eur,
        "revenue_per_mwh_capacity_per_year_eur": economics.revenue_per_mwh_capacity_per_year_eur,
    }
    if config is not None:
        summary["simulation_mode"] = config.simulation.mode
        summary["decision_timing"] = config.simulation.decision_timing or ""
        summary["is_oracle_upper_bound"] = int(config.simulation.is_oracle_upper_bound)
        summary["battery_power_mw"] = config.battery.power_mw
        summary["battery_capacity_mwh"] = config.battery.capacity_mwh
        summary["cyclic_soc"] = int(config.battery.cyclic_soc)
        summary["trading_fee_eur_per_mwh"] = config.costs.trading_fee_eur_per_mwh
        summary["degradation_cost_eur_per_mwh"] = config.costs.degradation_cost_eur_per_mwh_throughput
    if price_data is not None:
        summary["resolution"] = price_data.resolution_summary
        summary["simulation_steps"] = len(price_data.prices)

    pd.Series(summary, name="value").to_csv(output_dir / "summary.csv", header=True)

    if fig is not None:
        fig.write_html(output_dir / "dispatch_plot.html")
