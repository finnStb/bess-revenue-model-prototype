"""Langfristszenarien und Preis-Pfade für Forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import ProjectConfig, generate_synthetic_prices


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    price_multiplier: float
    volatility_scale: float


DEFAULT_SCENARIOS: list[Scenario] = [
    Scenario("base", "Referenzszenario", price_multiplier=1.0, volatility_scale=1.0),
    Scenario("high_renewables", "Mehr EE → niedrigere Mittelpreise", price_multiplier=0.85, volatility_scale=1.1),
    Scenario("gas_crisis", "Hohe Brennstoffpreise", price_multiplier=1.35, volatility_scale=1.3),
    Scenario("flat_battery_revenues", "Stabile Mittelpreise, wenig Spreizung", price_multiplier=1.0, volatility_scale=0.6),
]


def apply_scenario(prices: pd.Series, scenario: Scenario) -> pd.Series:
    """Basispreise mit Szenario-Annahmen skalieren."""
    mean = prices.mean()
    centered = prices - mean
    adjusted = mean * scenario.price_multiplier + centered * scenario.volatility_scale
    return adjusted.clip(lower=5).rename(f"price_{scenario.name}")


def build_forecast_prices(config: ProjectConfig, scenario: Scenario) -> pd.Series:
    """Für Forecasting: synthetische Basis + Szenario-Transformation."""
    base = generate_synthetic_prices(config)
    return apply_scenario(base, scenario)
