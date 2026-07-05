"""
Optimierungsmodell: nur Variablen, Nebenbedingungen, Zielfunktion.

Kein Plotten, kein CSV-Laden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from data_loader import ProjectConfig


@dataclass
class DispatchProblem:
    """Fertig aufgebautes PuLP-Problem — wird vom Solver gelöst."""

    problem: pulp.LpProblem
    charge: dict[int, pulp.LpVariable]
    discharge: dict[int, pulp.LpVariable]
    soc: dict[int, pulp.LpVariable]
    grid_export: dict[int, pulp.LpVariable]
    grid_import: dict[int, pulp.LpVariable]
    prices: pd.Series
    config: ProjectConfig
    dt_hours: np.ndarray


def build_model(
    prices: pd.Series,
    config: ProjectConfig,
    dt_hours: np.ndarray | None = None,
    initial_soc_mwh: float | None = None,
    cyclic_soc: bool | None = None,
) -> DispatchProblem:
    """
    MILP für Standalone-BESS am Day-Ahead-Markt.

    Entscheidungen pro Zeitschritt:
    - laden / entladen (nicht gleichzeitig)
    - Netzbezug / Netzeinspeisung
    - SoC-Entwicklung mit Wirkungsgrad
    """
    battery = config.battery
    grid = config.grid
    costs = config.costs

    n_steps = len(prices)
    if dt_hours is None:
        if config.simulation.timestep_hours == "auto":
            raise ValueError("dt_hours muss bei timestep_hours=auto übergeben werden.")
        dt = np.full(n_steps, float(config.simulation.timestep_hours))
    else:
        dt = np.asarray(dt_hours, dtype=float)
        if len(dt) != n_steps:
            raise ValueError(f"dt_hours Länge {len(dt)} passt nicht zu Preisen {n_steps}.")

    timesteps = range(n_steps)

    prob = pulp.LpProblem("bess_day_ahead_dispatch", pulp.LpMaximize)

    charge = pulp.LpVariable.dicts("charge", timesteps, lowBound=0, upBound=battery.power_mw)
    discharge = pulp.LpVariable.dicts("discharge", timesteps, lowBound=0, upBound=battery.power_mw)
    soc = pulp.LpVariable.dicts(
        "soc",
        range(n_steps + 1),
        lowBound=battery.soc_min_mwh,
        upBound=battery.soc_max_mwh,
    )
    grid_export = pulp.LpVariable.dicts("grid_export", timesteps, lowBound=0, upBound=grid.max_export_mw)
    grid_import = pulp.LpVariable.dicts("grid_import", timesteps, lowBound=0, upBound=grid.max_import_mw)

    # Binär: entweder laden oder entladen
    is_charging = pulp.LpVariable.dicts("is_charging", timesteps, cat=pulp.LpBinary)

    fee = costs.trading_fee_eur_per_mwh
    degradation = costs.degradation_cost_eur_per_mwh_throughput

    start_soc = battery.initial_soc_mwh if initial_soc_mwh is None else initial_soc_mwh
    enforce_cyclic = battery.cyclic_soc if cyclic_soc is None else cyclic_soc

    # Start-SoC
    prob += soc[0] == start_soc

    for t in timesteps:
        # Energiebilanz am Netzanschluss: Export = Entladen, Import = Laden
        prob += grid_export[t] == discharge[t]
        prob += grid_import[t] == charge[t]

        # Keine gleichzeitige Ladung und Entladung
        prob += charge[t] <= battery.power_mw * is_charging[t]
        prob += discharge[t] <= battery.power_mw * (1 - is_charging[t])

        # SoC-Dynamik (MWh)
        prob += (
            soc[t + 1]
            == soc[t]
            + dt[t] * battery.efficiency_charge * charge[t]
            - dt[t] * discharge[t] / battery.efficiency_discharge
        )

    if enforce_cyclic:
        prob += soc[n_steps] == start_soc

    # Zielfunktion: Arbitrage minus Handels- und Degradationskosten
    prob += pulp.lpSum(
        float(prices.iloc[t]) * dt[t] * (grid_export[t] - grid_import[t])
        - fee * dt[t] * (grid_export[t] + grid_import[t])
        - degradation * dt[t] * (charge[t] + discharge[t])
        for t in timesteps
    )

    return DispatchProblem(
        problem=prob,
        charge=charge,
        discharge=discharge,
        soc=soc,
        grid_export=grid_export,
        grid_import=grid_import,
        prices=prices,
        config=config,
        dt_hours=dt,
    )
