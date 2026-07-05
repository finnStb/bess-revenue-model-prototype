"""
Feature-Matrix für Preisprognose mit Open-Meteo Previous Runs (previous_day2).

Wetter-Input: ``open_meteo_previous_day2_causal`` — Prognose 48 h vor Lieferzeit,
verfügbar vor D-1 12:00 Gate Closure (im Gegensatz zu SMARD-ÜNB-Forecasts ~18:00).

Wetter-Features (Korrelations-Notebook):
- ``pv_ghi_idx``
- ``wind_onshore_speed_idx`` (linear m/s, nicht v³)
- ``wind_offshore_speed_idx``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_loader import BERLIN
from open_meteo_de_weather_index import (
    DEFAULT_START_DATE,
    load_de_weather_index,
)
from price_forecast_features import (
    CALENDAR_AND_PRICE_FEATURE_COLUMNS,
    TARGET_COLUMN,
    PriceForecastFeatureConfig,
    build_calendar_and_price_lag_features,
    load_smard_combined_dataframe,
    slice_hourly_regime,
)
from price_forecast_walkforward import (
    WalkForwardPriceForecastConfig,
    apply_resolution_regime,
)

OPEN_METEO_WEATHER_INPUT_MODE = "open_meteo_previous_day2_causal"

OPEN_METEO_WEATHER_COLUMNS = [
    "pv_ghi_idx",
    "wind_onshore_speed_idx",
    "wind_offshore_speed_idx",
]

OPEN_METEO_FEATURE_COLUMNS = [
    *CALENDAR_AND_PRICE_FEATURE_COLUMNS,
    *OPEN_METEO_WEATHER_COLUMNS,
]


def load_price_and_weather_frame(
    data_dir: Path,
    *,
    weather_index: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """SMARD-Preise (stündliche Ära) + Open-Meteo-DE-Index per Lieferzeitpunkt."""
    price_df = slice_hourly_regime(load_smard_combined_dataframe(data_dir))
    if TARGET_COLUMN not in price_df.columns:
        raise ValueError(f"Preis-Spalte {TARGET_COLUMN} fehlt in SMARD-Daten.")

    weather = weather_index if weather_index is not None else load_de_weather_index(data_dir)
    weather_cols = [c for c in OPEN_METEO_WEATHER_COLUMNS if c in weather.columns]
    missing = set(OPEN_METEO_WEATHER_COLUMNS) - set(weather_cols)
    if missing:
        raise ValueError(f"Wetter-Index fehlt Spalten: {sorted(missing)}")

    merged = price_df.join(weather[weather_cols], how="inner")
    return merged.sort_index()


def build_open_meteo_price_forecast_features(
    frame: pd.DataFrame,
    config: PriceForecastFeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """Kalender + Preis-Lags + Open-Meteo-Wetterindizes."""
    if config is None:
        config = PriceForecastFeatureConfig()

    missing_weather = [c for c in OPEN_METEO_WEATHER_COLUMNS if c not in frame.columns]
    if missing_weather:
        raise ValueError(f"Fehlende Wetter-Spalten: {missing_weather}")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Fehlende Zielspalte: {TARGET_COLUMN}")

    price = frame[TARGET_COLUMN].sort_index()
    base_features, auction_times = build_calendar_and_price_lag_features(price, config)
    features = base_features.copy()
    for col in OPEN_METEO_WEATHER_COLUMNS:
        features[col] = frame[col]

    return features[OPEN_METEO_FEATURE_COLUMNS], price.rename("target"), auction_times


def prepare_open_meteo_walkforward_frames(
    price_frame: pd.DataFrame,
    weather_index: pd.DataFrame,
    config: WalkForwardPriceForecastConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex, PriceForecastFeatureConfig]:
    """Walk-forward-Matrizen: Preise + Wetter, stündliche Ära."""
    regime_prices = apply_resolution_regime(price_frame, config.resolution_regime)
    weather = weather_index.copy()
    if weather.index.tz is None:
        weather.index = weather.index.tz_localize("UTC").tz_convert("Europe/Berlin")

    weather = weather.loc[weather.index < regime_prices.index.max() + pd.Timedelta(hours=1)]
    merged = regime_prices[[TARGET_COLUMN]].join(
        weather[[c for c in OPEN_METEO_WEATHER_COLUMNS if c in weather.columns]],
        how="inner",
    )

    feature_cfg = PriceForecastFeatureConfig(
        auction_hour=config.auction_hour,
        auction_minute=config.auction_minute,
        sma_window_days=config.sma_window_days,
    )
    features, target, auction_times = build_open_meteo_price_forecast_features(merged, feature_cfg)

    valid = features.notna().all(axis=1) & target.notna()
    features = features.loc[valid]
    target = target.loc[valid]
    auction_times = auction_times[valid.to_numpy()]

    return features, target, auction_times, feature_cfg


def default_open_meteo_first_test_month(min_train_rows: int = 3_000) -> str:
    """
    Erster Testmonat mit genug Wetter+Preis-Historie für ``min_train_rows``.

    Wetter ab DEFAULT_START_DATE (März 2024) → bei 3_000 h Trainingsminimum ca. ab Juli 2024.
    """
    weather_start = pd.Timestamp(DEFAULT_START_DATE, tz=BERLIN)
    hours_needed = min_train_rows + 24 * 7  # Puffer für Lags
    first_test = weather_start + pd.Timedelta(hours=hours_needed)
    return first_test.to_period("M").strftime("%Y-%m")
