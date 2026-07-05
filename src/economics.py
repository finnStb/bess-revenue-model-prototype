"""Erlöse, Kosten, Degradation und Kennzahlen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import ProjectConfig
from solver import DispatchResult


@dataclass
class EconomicsResult:
    gross_revenue_eur: float
    trading_costs_eur: float
    degradation_costs_eur: float
    net_revenue_eur: float
    energy_throughput_mwh: float
    full_equivalent_cycles: float
    revenue_per_mw_per_year_eur: float
    revenue_per_mwh_capacity_per_year_eur: float
    negative_price_hours: float
    negative_price_share_pct: float
    avg_price_eur_per_mwh: float
    cashflow: pd.DataFrame


def calculate_revenue(
    result: DispatchResult,
    config: ProjectConfig,
    settlement_prices: pd.Series | None = None,
) -> EconomicsResult:
    """Erlöse, variable Kosten und KPIs aus dem Dispatch-Ergebnis ableiten."""
    dt = result.dt_hours
    costs = config.costs
    prices = settlement_prices if settlement_prices is not None else result.prices

    export_mwh = result.grid_export_mw * dt
    import_mwh = result.grid_import_mw * dt
    charge_mwh = result.charge_mw * dt
    discharge_mwh = result.discharge_mw * dt

    gross = float((prices * (export_mwh - import_mwh)).sum())
    trading_costs = float(costs.trading_fee_eur_per_mwh * (export_mwh + import_mwh).sum())
    throughput = float(charge_mwh.sum() + discharge_mwh.sum())
    degradation_costs = float(costs.degradation_cost_eur_per_mwh_throughput * throughput)
    net = gross - trading_costs - degradation_costs

    cycles = throughput / (2 * config.battery.capacity_mwh)

    sim_hours = float(dt.sum())
    hours_per_year = 8760
    annualization_factor = hours_per_year / sim_hours if sim_hours > 0 else 0

    neg_mask = prices.values < 0
    negative_price_hours = float(dt[neg_mask].sum())
    negative_price_share_pct = 100.0 * negative_price_hours / sim_hours if sim_hours > 0 else 0.0
    avg_price = float(np.average(prices.values, weights=dt))

    cashflow = pd.DataFrame(
        {
            "price_eur_per_mwh": prices.values,
            "charge_mw": result.charge_mw.values,
            "discharge_mw": result.discharge_mw.values,
            "grid_export_mw": result.grid_export_mw.values,
            "grid_import_mw": result.grid_import_mw.values,
        },
        index=result.charge_mw.index,
    )
    cashflow["revenue_eur"] = prices.values * (export_mwh - import_mwh)
    cashflow["trading_cost_eur"] = costs.trading_fee_eur_per_mwh * (export_mwh + import_mwh)
    cashflow["degradation_cost_eur"] = (
        costs.degradation_cost_eur_per_mwh_throughput * (charge_mwh + discharge_mwh)
    )
    cashflow["net_revenue_eur"] = (
        cashflow["revenue_eur"] - cashflow["trading_cost_eur"] - cashflow["degradation_cost_eur"]
    )

    return EconomicsResult(
        gross_revenue_eur=gross,
        trading_costs_eur=trading_costs,
        degradation_costs_eur=degradation_costs,
        net_revenue_eur=net,
        energy_throughput_mwh=throughput,
        full_equivalent_cycles=cycles,
        revenue_per_mw_per_year_eur=net * annualization_factor / config.battery.power_mw,
        revenue_per_mwh_capacity_per_year_eur=net * annualization_factor / config.battery.capacity_mwh,
        negative_price_hours=negative_price_hours,
        negative_price_share_pct=negative_price_share_pct,
        avg_price_eur_per_mwh=avg_price,
        cashflow=cashflow,
    )
