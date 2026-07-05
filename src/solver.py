"""Solver: Problem starten, Status prüfen, Ergebnisse zurückgeben."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from model import DispatchProblem


@dataclass
class DispatchResult:
    status: str
    objective_eur: float
    charge_mw: pd.Series
    discharge_mw: pd.Series
    soc_mwh: pd.Series
    grid_export_mw: pd.Series
    grid_import_mw: pd.Series
    prices: pd.Series
    dt_hours: np.ndarray


def solve(dispatch: DispatchProblem, solver: str = "CBC") -> DispatchResult:
    """MILP lösen und Zeitreihen-Ergebnis zurückgeben."""
    solver_map = {
        "CBC": pulp.PULP_CBC_CMD(msg=False),
        "HiGHS": pulp.HiGHS(msg=False),
    }
    pulp_solver = solver_map.get(solver, pulp.PULP_CBC_CMD(msg=False))

    status_code = dispatch.problem.solve(pulp_solver)
    status = pulp.LpStatus[status_code]

    if status != "Optimal":
        raise RuntimeError(f"Optimierung fehlgeschlagen: {status}")

    n = len(dispatch.prices)
    index = dispatch.prices.index

    soc_values = [pulp.value(dispatch.soc[t]) or 0.0 for t in range(n + 1)]
    dt0 = float(dispatch.dt_hours[0])
    soc_index = pd.DatetimeIndex([index[0] - pd.Timedelta(hours=dt0)] + list(index))

    return DispatchResult(
        status=status,
        objective_eur=float(pulp.value(dispatch.problem.objective) or 0.0),
        charge_mw=pd.Series(
            [pulp.value(dispatch.charge[t]) or 0.0 for t in range(n)],
            index=index,
            name="charge_mw",
        ),
        discharge_mw=pd.Series(
            [pulp.value(dispatch.discharge[t]) or 0.0 for t in range(n)],
            index=index,
            name="discharge_mw",
        ),
        soc_mwh=pd.Series(soc_values, index=soc_index, name="soc_mwh"),
        grid_export_mw=pd.Series(
            [pulp.value(dispatch.grid_export[t]) or 0.0 for t in range(n)],
            index=index,
            name="grid_export_mw",
        ),
        grid_import_mw=pd.Series(
            [pulp.value(dispatch.grid_import[t]) or 0.0 for t in range(n)],
            index=index,
            name="grid_import_mw",
        ),
        prices=dispatch.prices,
        dt_hours=dispatch.dt_hours,
    )
