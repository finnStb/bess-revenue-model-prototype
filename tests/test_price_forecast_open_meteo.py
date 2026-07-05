"""Tests für Open-Meteo-Preis-Forecast-Features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN  # noqa: E402
from open_meteo_de_weather_index import DEFAULT_START_DATE  # noqa: E402
from price_forecast_features import TARGET_COLUMN  # noqa: E402
from price_forecast_features_open_meteo import (  # noqa: E402
    OPEN_METEO_FEATURE_COLUMNS,
    OPEN_METEO_WEATHER_COLUMNS,
    build_open_meteo_price_forecast_features,
)
from price_forecast_gbm import (  # noqa: E402
    HistGbmPriceForecastBacktestConfig,
    run_histgbm_open_meteo_price_forecast_backtest,
)
from price_forecast_ridge import (  # noqa: E402
    RidgePriceForecastBacktestConfig,
    run_ridge_open_meteo_price_forecast_backtest,
)


def _synthetic_frame(n_days: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2024-01-01", periods=24 * n_days, freq="h", tz=BERLIN)
    rng = np.random.default_rng(0)
    price = 80 + 20 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 5, len(idx))
    prices = pd.DataFrame({TARGET_COLUMN: price}, index=idx)
    weather = pd.DataFrame(
        {
            "pv_ghi_idx": np.clip(200 + 150 * np.sin(np.pi * idx.hour / 12), 0, None),
            "wind_onshore_speed_idx": 6 + rng.normal(0, 1, len(idx)),
            "wind_offshore_speed_idx": 8 + rng.normal(0, 1.5, len(idx)),
        },
        index=idx,
    )
    weather = weather.loc[weather.index >= pd.Timestamp(DEFAULT_START_DATE, tz=BERLIN)]
    return prices, weather


def test_open_meteo_feature_columns():
    prices, weather = _synthetic_frame(n_days=60)
    merged = prices.join(weather, how="inner")
    features, _, _ = build_open_meteo_price_forecast_features(merged)
    assert list(features.columns) == OPEN_METEO_FEATURE_COLUMNS
    assert all(c in features.columns for c in OPEN_METEO_WEATHER_COLUMNS)


def test_open_meteo_histgbm_backtest_runs():
    prices, weather = _synthetic_frame(n_days=200)
    config = HistGbmPriceForecastBacktestConfig(
        first_test_month="2024-05-01",
        last_test_month="2024-06-01",
        min_train_rows=500,
        max_iter=30,
    )
    result = run_histgbm_open_meteo_price_forecast_backtest(prices, weather, config)
    assert len(result.forecasts) > 0
    assert result.last_fold_permutation_importance is not None
    assert len(result.last_fold_permutation_importance) == len(OPEN_METEO_FEATURE_COLUMNS)


def test_open_meteo_ridge_backtest_runs():
    prices, weather = _synthetic_frame(n_days=200)
    config = RidgePriceForecastBacktestConfig(
        first_test_month="2024-05-01",
        last_test_month="2024-06-01",
        min_train_rows=500,
    )
    result = run_ridge_open_meteo_price_forecast_backtest(prices, weather, config)
    assert len(result.forecasts) > 0
    assert len(result.coefficients) > 0
    assert set(result.coefficients.columns) >= set(OPEN_METEO_FEATURE_COLUMNS)
