"""
YAML-Configs beschreiben einen Anlagefall (Battery, Kosten, Datenfenster, Forecast-Defaults).

Strategie / Laufmodus (Oracle, Naive, ML-Dispatch) wird im Code gesetzt — nicht pro Modell
eine eigene Config-Datei.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from data_loader import (
    NAIVE_FORECAST_MODE,
    ORACLE_UPPER_BOUND_MODE,
    ForecastConfig,
    ProjectConfig,
    load_config,
)
from forecast import warmup_load_start

DEFAULT_CASE_CONFIG = Path("configs/default.yaml")


def load_case_config(path: str | Path | None = None) -> ProjectConfig:
    """Anlagefall aus YAML laden (ohne Strategie/Laufmodus)."""
    return load_config(path or DEFAULT_CASE_CONFIG)


def with_simulation_window(
    config: ProjectConfig,
    *,
    start: str,
    end: str,
    timestep_hours: float | str = "auto",
    data_source: str = "csv",
    price_csv: str = "auto",
) -> ProjectConfig:
    return replace(
        config,
        simulation=replace(
            config.simulation,
            start=start,
            end=end,
            timestep_hours=timestep_hours,
            data_source=data_source,
            price_csv=price_csv,
        ),
    )


def with_oracle_upper_bound(config: ProjectConfig) -> ProjectConfig:
    """Perfect-Foresight-Benchmark über das konfigurierte Fenster."""
    return replace(
        config,
        battery=replace(config.battery, cyclic_soc=True),
        simulation=replace(
            config.simulation,
            mode=ORACLE_UPPER_BOUND_MODE,
            price_input="historical_day_ahead_smard",
            decision_timing="ex_post",
        ),
    )


def with_naive_forecast_backtest(config: ProjectConfig) -> ProjectConfig:
    """Rollierender Forecast-Dispatch, Abrechnung mit realen Preisen."""
    return replace(
        config,
        battery=replace(config.battery, cyclic_soc=False),
        simulation=replace(
            config.simulation,
            mode=NAIVE_FORECAST_MODE,
            price_input="historical_day_ahead_smard",
            decision_timing="day_ahead_gate_closure",
        ),
    )


def require_forecast_config(config: ProjectConfig) -> ForecastConfig:
    if config.forecast is None:
        raise ValueError("Case-Config braucht einen forecast-Block für Forecast-Strategien.")
    return config.forecast


def naive_load_start_for_window(config: ProjectConfig, dispatch_start: str) -> str:
    fc = require_forecast_config(config)
    return warmup_load_start(
        dispatch_start,
        fc.lookback_hours,
        fc.auction_hour,
        fc.auction_minute,
    ).strftime("%Y-%m-%d")


def config_oracle_for_window(
    dispatch_start: str,
    dispatch_end: str,
    *,
    case_path: str | Path | None = None,
) -> ProjectConfig:
    base = load_case_config(case_path)
    return with_oracle_upper_bound(
        with_simulation_window(
            base,
            start=dispatch_start,
            end=dispatch_end,
            timestep_hours="auto",
        )
    )


def config_naive_for_window(
    dispatch_start: str,
    dispatch_end: str,
    *,
    case_path: str | Path | None = None,
) -> tuple[ProjectConfig, ForecastConfig]:
    base = load_case_config(case_path)
    fc = require_forecast_config(base)
    load_start = naive_load_start_for_window(base, dispatch_start)
    config = with_naive_forecast_backtest(
        with_simulation_window(
            base,
            start=load_start,
            end=dispatch_end,
            timestep_hours=1.0,
        )
    )
    return config, fc


def config_forecast_dispatch_for_window(
    dispatch_start: str,
    dispatch_end: str,
    *,
    case_path: str | Path | None = None,
) -> ProjectConfig:
    """Rolling dispatch für ML-Forecast-Serien (gleiche Battery-Annahmen wie Naive)."""
    base = load_case_config(case_path)
    return with_naive_forecast_backtest(
        with_simulation_window(
            base,
            start=dispatch_start,
            end=dispatch_end,
            timestep_hours=1.0,
        )
    )
