"""Pragmatische Tests für Batterie-Restriktionen."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from case_config import load_case_config, with_oracle_upper_bound
from data_loader import (
    DE_LU_DAY_AHEAD_QH_DELIVERY_START,
    ProjectConfig,
    apply_de_lu_day_ahead_resolution,
    apply_de_lu_delivery_resolution_df,
)
from model import build_model
from solver import solve

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config() -> ProjectConfig:
    return with_oracle_upper_bound(load_case_config(ROOT / "configs" / "default.yaml"))


@pytest.fixture
def prices() -> pd.Series:
    index = pd.date_range("2024-01-01", periods=24, freq="h")
    # Starkes Spread-Muster → Batterie sollte laden/entladen
    values = [30, 25, 20, 18, 20, 35, 60, 90, 100, 80, 50, 40,
              35, 30, 28, 35, 50, 80, 120, 100, 70, 50, 40, 30]
    return pd.Series(values, index=index, name="price_eur_per_mwh")


def test_no_simultaneous_charge_discharge(config: ProjectConfig, prices: pd.Series) -> None:
    result = solve(build_model(prices, config, dt_hours=np.full(len(prices), 1.0)))
    simultaneous = (result.charge_mw > 1e-4) & (result.discharge_mw > 1e-4)
    assert not simultaneous.any()


def test_soc_within_bounds(config: ProjectConfig, prices: pd.Series) -> None:
    result = solve(build_model(prices, config, dt_hours=np.full(len(prices), 1.0)))
    soc = result.soc_mwh.iloc[1:]  # ohne initialen Punkt davor

    assert soc.min() >= config.battery.soc_min_mwh - 1e-4
    assert soc.max() <= config.battery.soc_max_mwh + 1e-4


def test_power_limits(config: ProjectConfig, prices: pd.Series) -> None:
    result = solve(build_model(prices, config, dt_hours=np.full(len(prices), 1.0)))
    pmax = config.battery.power_mw

    assert result.charge_mw.max() <= pmax + 1e-4
    assert result.discharge_mw.max() <= pmax + 1e-4


def test_cyclic_soc_end_equals_start(config: ProjectConfig, prices: pd.Series) -> None:
    cfg = replace(
        config,
        battery=replace(config.battery, cyclic_soc=True, initial_soc_fraction=0.5),
    )
    dt = np.full(len(prices), 1.0)
    result = solve(build_model(prices, cfg, dt_hours=dt))
    assert abs(result.soc_mwh.iloc[-1] - cfg.battery.initial_soc_mwh) < 1e-3


def test_de_lu_resolution_before_cutoff_is_hourly() -> None:
    idx = pd.date_range("2025-09-01", periods=96, freq="15min", tz="Europe/Berlin")
    values = np.repeat(np.linspace(50, 100, 24), 4)
    raw = pd.Series(values, index=idx, name="price_eur_per_mwh")
    prepared = apply_de_lu_day_ahead_resolution(raw)
    assert prepared.resolution_summary == "hourly"
    assert len(prepared.prices) == 24
    assert np.allclose(prepared.dt_hours, 1.0)


def test_de_lu_resolution_after_cutoff_is_quarterhour() -> None:
    idx = pd.date_range("2025-10-01", periods=96, freq="15min", tz="Europe/Berlin")
    values = np.linspace(40, 120, 96)
    raw = pd.Series(values, index=idx, name="price_eur_per_mwh")
    prepared = apply_de_lu_day_ahead_resolution(raw)
    assert prepared.resolution_summary == "quarterhour"
    assert len(prepared.prices) == 96
    assert np.allclose(prepared.dt_hours, 0.25)


def test_de_lu_delivery_resolution_df_mixed_columns() -> None:
    idx = pd.date_range("2025-09-30", periods=192, freq="15min", tz="Europe/Berlin")
    prices = np.repeat(np.linspace(50, 100, 48), 4)
    load = np.repeat(np.linspace(10000, 12000, 48), 4)
    raw = pd.DataFrame(
        {
            "timestamp": idx,
            "price_eur_per_mwh": prices,
            "forecast_load_mw": load,
        }
    )
    resolved = apply_de_lu_delivery_resolution_df(raw)
    pre = resolved[resolved["timestamp"] < pd.Timestamp("2025-10-01", tz="Europe/Berlin")]
    post = resolved[resolved["timestamp"] >= pd.Timestamp("2025-10-01", tz="Europe/Berlin")]
    assert len(pre) == 24
    assert len(post) == 96
    deltas_pre = pre["timestamp"].diff().dropna().dt.total_seconds() / 3600
    deltas_post = post["timestamp"].diff().dropna().dt.total_seconds() / 60
    assert deltas_pre.median() == 1.0
    assert deltas_post.median() == 15.0
