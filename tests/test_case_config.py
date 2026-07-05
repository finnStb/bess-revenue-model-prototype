"""Tests für Case-Config vs. Laufmodus."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from case_config import (  # noqa: E402
    config_oracle_for_window,
    load_case_config,
    with_naive_forecast_backtest,
    with_oracle_upper_bound,
)
from data_loader import NAIVE_FORECAST_MODE, ORACLE_UPPER_BOUND_MODE


def test_default_yaml_has_no_mode():
    cfg = load_case_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    assert cfg.simulation.mode is None
    assert cfg.forecast is not None


def test_oracle_mode_sets_cyclic_soc():
    case = load_case_config()
    oracle = with_oracle_upper_bound(case)
    assert oracle.simulation.mode == ORACLE_UPPER_BOUND_MODE
    assert oracle.battery.cyclic_soc is True


def test_naive_mode_clears_cyclic_soc():
    case = load_case_config()
    naive = with_naive_forecast_backtest(case)
    assert naive.simulation.mode == NAIVE_FORECAST_MODE
    assert naive.battery.cyclic_soc is False


def test_oracle_for_window():
    cfg = config_oracle_for_window("2025-08-01", "2025-09-30")
    assert cfg.simulation.start == "2025-08-01"
    assert cfg.simulation.end == "2025-09-30"
    assert cfg.simulation.is_oracle_upper_bound
