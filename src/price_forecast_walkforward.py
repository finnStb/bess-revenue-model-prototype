"""Gemeinsame Walk-forward-Infrastruktur für Preis-Forecast-Modelle (Ridge, GBM, …)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import BERLIN
from price_forecast_features import (
    PriceForecastFeatureConfig,
    build_price_forecast_features,
    slice_hourly_regime,
    slice_quarterhour_regime,
)


@dataclass(frozen=True)
class WalkForwardPriceForecastConfig:
    first_test_month: str
    last_test_month: str
    min_train_rows: int = 5_000
    auction_hour: int = 12
    auction_minute: int = 0
    sma_window_days: int = 30
    resolution_regime: str = "hourly"


@dataclass
class FoldMetrics:
    test_month: str
    train_rows: int
    test_rows: int
    mae: float
    rmse: float
    r2: float


def iter_test_months(first: str, last: str) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    periods = pd.period_range(first, last, freq="M")
    folds: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for period in periods:
        start = period.to_timestamp(how="start").tz_localize(BERLIN)
        end = period.to_timestamp(how="end").tz_localize(BERLIN) + pd.Timedelta(hours=23, minutes=59)
        folds.append((start, end, str(period)))
    return folds


def apply_resolution_regime(frame: pd.DataFrame, regime: str) -> pd.DataFrame:
    if regime == "hourly":
        return slice_hourly_regime(frame)
    if regime == "quarterhour":
        return slice_quarterhour_regime(frame)
    raise ValueError(f"Unbekanntes resolution_regime: {regime}")


def prepare_walkforward_frames(
    frame: pd.DataFrame,
    config: WalkForwardPriceForecastConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex, PriceForecastFeatureConfig]:
    regime_frame = apply_resolution_regime(frame, config.resolution_regime)
    feature_cfg = PriceForecastFeatureConfig(
        auction_hour=config.auction_hour,
        auction_minute=config.auction_minute,
        sma_window_days=config.sma_window_days,
    )
    features, target, auction_times = build_price_forecast_features(regime_frame, feature_cfg)

    valid = features.notna().all(axis=1) & target.notna()
    features = features.loc[valid]
    target = target.loc[valid]
    auction_times = auction_times[valid.to_numpy()]

    return features, target, auction_times, feature_cfg


def compute_fold_metrics(y_test: pd.Series, y_hat: pd.Series) -> tuple[float, float, float]:
    err = y_hat - y_test
    mae = float(err.abs().mean())
    rmse = float(np.sqrt((err**2).mean()))
    ss_res = float((err**2).sum())
    ss_tot = float(((y_test - y_test.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return mae, rmse, r2


def fold_metrics_to_dataframe(folds: list[FoldMetrics], extra_columns: dict[str, list] | None = None) -> pd.DataFrame:
    rows = [
        {
            "test_month": f.test_month,
            "train_rows": f.train_rows,
            "test_rows": f.test_rows,
            "mae": f.mae,
            "rmse": f.rmse,
            "r2": f.r2,
        }
        for f in folds
    ]
    df = pd.DataFrame(rows)
    if extra_columns:
        for key, values in extra_columns.items():
            df[key] = values
    return df
