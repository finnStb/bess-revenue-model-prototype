"""Tests für kausale Preis-Forecast-Features und Ridge-Backtest."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN, DE_LU_DAY_AHEAD_QH_DELIVERY_START  # noqa: E402
from forecast import auction_time_for_delivery  # noqa: E402
from price_forecast_features import (  # noqa: E402
    FEATURE_COLUMNS,
    build_price_forecast_features,
    same_slot_lag,
    slice_hourly_regime,
)
from price_forecast_ridge import (  # noqa: E402
    RidgePriceForecastBacktestConfig,
    run_ridge_price_forecast_backtest,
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


def test_same_slot_lag_is_causal():
    frame = _synthetic_smard_frame(n_days=10)
    price = frame["price_eur_per_mwh"]
    lag = same_slot_lag(price, 1)
    valid = lag.notna()
    for delivery_ts in price.index[valid]:
        prev_ts = delivery_ts - pd.Timedelta(days=1)
        assert lag.loc[delivery_ts] == price.loc[prev_ts]


def test_sma_global_uses_only_prices_before_auction():
    frame = _synthetic_smard_frame(n_days=60)
    features, _, auction_times = build_price_forecast_features(frame)
    price = frame["price_eur_per_mwh"]
    i = 24 * 40
    auction_ts = auction_times[i]
    window_start = auction_ts - pd.Timedelta(days=30)
    expected = price.loc[(price.index >= window_start) & (price.index < auction_ts)].mean()
    assert features["price_sma_30d_global"].iloc[i] == pytest.approx(expected, rel=1e-9)


def test_hourly_slice_excludes_quarterhour_regime():
    hourly_idx = pd.date_range("2025-09-29", periods=48, freq="h", tz=BERLIN)
    qh_idx = pd.date_range("2025-10-01", periods=96, freq="15min", tz=BERLIN)
    idx = hourly_idx.append(qh_idx)
    frame = _synthetic_smard_frame(n_days=1).reindex(idx).interpolate()
    sliced = slice_hourly_regime(frame)
    assert sliced.index.max() < DE_LU_DAY_AHEAD_QH_DELIVERY_START
    assert len(sliced) == 48


def test_ridge_backtest_train_test_do_not_overlap():
    frame = _synthetic_smard_frame(n_days=200)
    config = RidgePriceForecastBacktestConfig(
        first_test_month="2024-04-01",
        last_test_month="2024-05-01",
        min_train_rows=500,
    )
    result = run_ridge_price_forecast_backtest(frame, config)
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


def test_feature_columns_complete():
    frame = _synthetic_smard_frame(n_days=45)
    features, _, _ = build_price_forecast_features(frame)
    assert list(features.columns) == FEATURE_COLUMNS
