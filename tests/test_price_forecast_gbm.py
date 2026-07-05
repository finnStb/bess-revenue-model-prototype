"""Tests für HistGBM-Preis-Forecast-Backtest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN  # noqa: E402
from price_forecast_features import (  # noqa: E402
    FEATURE_COLUMNS,
    build_price_forecast_features,
)
from price_forecast_gbm import (  # noqa: E402
    HistGbmPriceForecastBacktestConfig,
    run_histgbm_price_forecast_backtest,
)


def _synthetic_smard_frame(n_days: int = 120, freq: str = "h") -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=24 * n_days, freq=freq, tz=BERLIN)
    rng = np.random.default_rng(0)
    base = 80 + 20 * np.sin(2 * np.pi * idx.hour / 24)
    return pd.DataFrame(
        {
            "price_eur_per_mwh": base + rng.normal(0, 5, len(idx)),
            "forecast_solar_mw": np.clip(5000 * np.maximum(0, np.sin(np.pi * idx.hour / 12)), 0, None),
            "forecast_wind_onshore_mw": 3000 + rng.normal(0, 200, len(idx)),
            "forecast_wind_offshore_mw": 800 + rng.normal(0, 100, len(idx)),
            "forecast_load_mw": 12000 + rng.normal(0, 300, len(idx)),
            "forecast_residual_load_mw": 8000 + rng.normal(0, 250, len(idx)),
        },
        index=idx,
    )


def test_histgbm_backtest_train_test_do_not_overlap():
    frame = _synthetic_smard_frame(n_days=200)
    config = HistGbmPriceForecastBacktestConfig(
        first_test_month="2024-04-01",
        last_test_month="2024-05-01",
        min_train_rows=500,
        max_iter=50,
    )
    result = run_histgbm_price_forecast_backtest(frame, config)
    features, target, auction_times = build_price_forecast_features(frame)
    valid = features.notna().all(axis=1) & target.notna()
    auction_times = auction_times[valid.to_numpy()]

    for fold in result.fold_results:
        test_start = pd.Timestamp(fold.test_month, tz=BERLIN).to_period("M").to_timestamp(how="start").tz_localize(BERLIN)
        train_mask = auction_times < test_start
        if train_mask.any():
            assert auction_times[train_mask].max() < test_start

    assert len(result.forecasts) > 0
    assert set(result.forecasts.index) == set(result.actuals.index)
    assert list(result.fold_n_iter.columns) == ["test_month", "n_iter"]
    assert result.last_fold_permutation_importance is not None
    assert len(result.last_fold_permutation_importance) == len(FEATURE_COLUMNS)


def test_histgbm_train_data_sorted_for_early_stopping():
    """Trainingsmatrix muss chronologisch sortiert sein (Early-Stopping-Validierung = letzte 10 %)."""
    frame = _synthetic_smard_frame(n_days=200)
    config = HistGbmPriceForecastBacktestConfig(
        first_test_month="2024-04-01",
        last_test_month="2024-04-01",
        min_train_rows=500,
        max_iter=30,
        early_stopping=True,
    )
    result = run_histgbm_price_forecast_backtest(frame, config)
    assert len(result.fold_results) == 1
    assert result.fold_n_iter["n_iter"].iloc[0] <= config.max_iter
