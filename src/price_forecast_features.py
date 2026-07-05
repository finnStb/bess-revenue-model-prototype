"""
Kausale Feature-Matrix für Day-Ahead-Preisprognosen (SMARD).

Feature-Klassen
---------------
**Strikt kausal für D-1 12:00 CET (Gate Closure):**
- Kalenderfeatures am Lieferzeitpunkt
- Preis-Lags / Rolling / ``price_sma_30d_global`` nur aus realisierten Preisen mit
  ``delivery_ts < auction_ts``

**Lookahead-Experiment — ``public_system_forecast_proxy``:**
- SMARD-Spalten Wind/PV/Last/Residuallast (nur Forecasts, keine Actuals)

SMARD „Day-Ahead“-Prognosen sind **kein** Input für Gebote vor 12:00. ÜNB stellt sie laut
SMARD typischerweise **um 18:00 D-1** für den Folgetag bereit — also **nach** der
Day-Ahead-Auktion (~12:00 Gebote, ~12:45 Ergebnis). Der Name meint „Prognose für den
nächsten Liefertag“, nicht „vor der DA-Auktion verfügbar“.

Wir nutzen sie bewusst als **Transparenz-/Systemprognose-Proxy**: sinnvoll für Forschung
(„wie viel Signal steckt in öffentlichen Forecasts?“), aber **kein** strikt kausaler
Bidding-Backtest. Siehe ``agent_memory/decisions.md`` (Abschnitt SMARD forecast timing).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import BERLIN, DE_LU_DAY_AHEAD_QH_DELIVERY_START, resolve_smard_price_csv_path
from forecast import auction_time_for_delivery

# SMARD Wind/PV/Last als Feature — bewusst NICHT vor 12:00 verfügbar (ÜNB ~18:00 D-1).
SMARD_FORECAST_INPUT_MODE = "public_system_forecast_proxy"

FORECAST_COLUMNS = {
    "forecast_solar_mw": "forecast_pv",
    "forecast_wind_onshore_mw": "forecast_wind_onshore",
    "forecast_wind_offshore_mw": "forecast_wind_offshore",
    "forecast_load_mw": "forecast_grid_load",
    "forecast_residual_load_mw": "forecast_residual_load",
}

TARGET_COLUMN = "price_eur_per_mwh"

CALENDAR_AND_PRICE_FEATURE_COLUMNS = [
    "sin_time_of_day",
    "cos_time_of_day",
    "sin_day_of_year",
    "cos_day_of_year",
    "weekday",
    "is_weekend",
    "is_holiday_de",
    "lag_price_1d",
    "lag_price_2d",
    "lag_price_7d",
    "rolling_mean_7d",
    "rolling_std_7d",
    "price_sma_30d_global",
]

FEATURE_COLUMNS = [
    "sin_time_of_day",
    "cos_time_of_day",
    "sin_day_of_year",
    "cos_day_of_year",
    "weekday",
    "is_weekend",
    "is_holiday_de",
    "forecast_pv",
    "forecast_wind_onshore",
    "forecast_wind_offshore",
    "forecast_grid_load",
    "forecast_residual_load",
    "lag_price_1d",
    "lag_price_2d",
    "lag_price_7d",
    "rolling_mean_7d",
    "rolling_std_7d",
    "price_sma_30d_global",
]


@dataclass(frozen=True)
class PriceForecastFeatureConfig:
    auction_hour: int = 12
    auction_minute: int = 0
    sma_window_days: int = 30
    rolling_window_days: int = 7


def load_smard_combined_dataframe(data_dir: Path) -> pd.DataFrame:
    """Breite SMARD-CSV (Preis + Forecasts) laden."""
    raw_dir = data_dir / "raw"
    price_path = resolve_smard_price_csv_path(raw_dir, "auto")
    combined_path = raw_dir / price_path.name.replace("smard_day_ahead_", "smard_data_", 1)
    path = combined_path if combined_path.exists() else price_path

    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(BERLIN)
    return df.set_index("timestamp").sort_index()


def slice_hourly_regime(frame: pd.DataFrame) -> pd.DataFrame:
    """Nur stündliche Ära (Liefertag vor 01.10.2025) — homogene Slot-Geometrie."""
    return frame.loc[frame.index < DE_LU_DAY_AHEAD_QH_DELIVERY_START].copy()


def slice_quarterhour_regime(frame: pd.DataFrame) -> pd.DataFrame:
    """Nur 15-min-Ära ab 01.10.2025."""
    return frame.loc[frame.index >= DE_LU_DAY_AHEAD_QH_DELIVERY_START].copy()


def _easter_sunday(year: int) -> date:
    """Gregorianischer Osteralgorithmus (Meeus/Jones/Butcher)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def german_national_holidays(year: int) -> set[date]:
    """Bundesweite Feiertage (ohne rein landesspezifische)."""
    easter = _easter_sunday(year)
    from datetime import timedelta

    good_friday = easter - timedelta(days=2)
    easter_monday = easter + timedelta(days=1)
    ascension = easter + timedelta(days=39)
    whit_monday = easter + timedelta(days=50)
    return {
        date(year, 1, 1),
        good_friday,
        easter_monday,
        date(year, 5, 1),
        ascension,
        whit_monday,
        date(year, 10, 3),
        date(year, 12, 25),
        date(year, 12, 26),
    }


def delivery_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.normalize()


def auction_times_for_index(
    delivery_index: pd.DatetimeIndex,
    auction_hour: int,
    auction_minute: int,
) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        [
            auction_time_for_delivery(ts, auction_hour, auction_minute)
            for ts in delivery_index
        ],
        tz=BERLIN,
    )


def same_slot_lag(price: pd.Series, days: int) -> pd.Series:
    """Realisierter Preis am gleichen Uhrzeit-Slot ``days`` Kalendertage früher."""
    shifted = price.index - pd.Timedelta(days=days)
    return price.reindex(shifted).set_axis(price.index)


def global_price_mean_before_auction(
    delivery_index: pd.DatetimeIndex,
    price_values: np.ndarray,
    auction_times: pd.DatetimeIndex,
    window_days: int,
) -> np.ndarray:
    """
    Gleitender globaler Preis-Mittelwert über alle Slots mit
    ``delivery_ts in [auction - window, auction)``.
    """
    out = np.full(len(delivery_index), np.nan)
    window = pd.Timedelta(days=window_days)
    for i, auction_ts in enumerate(auction_times):
        window_start = auction_ts - window
        start = delivery_index.searchsorted(window_start, side="left")
        end = delivery_index.searchsorted(auction_ts, side="left")
        if end > start:
            out[i] = price_values[start:end].mean()
    return out


def build_calendar_and_price_lag_features(
    price: pd.Series,
    config: PriceForecastFeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Kalender + kausale Preis-Lags (ohne SMARD-Forecasts)."""
    if config is None:
        config = PriceForecastFeatureConfig()

    index = price.sort_index().index
    auction_times = auction_times_for_index(index, config.auction_hour, config.auction_minute)

    local = index.tz_convert(BERLIN)
    hour_frac = local.hour + local.minute / 60.0
    day_of_year = local.dayofyear

    holiday_cache: dict[int, set[date]] = {}
    delivery_days = delivery_dates(index)
    is_holiday = []
    for d in delivery_days:
        y = d.year
        if y not in holiday_cache:
            holiday_cache[y] = german_national_holidays(y)
        is_holiday.append(d.date() in holiday_cache[y])

    lag_stack = pd.concat([same_slot_lag(price, d) for d in range(1, 8)], axis=1)
    rolling_mean_7d = lag_stack.mean(axis=1)
    rolling_std_7d = lag_stack.std(axis=1)
    lag_1d = same_slot_lag(price, 1)
    lag_2d = same_slot_lag(price, 2)
    lag_7d = same_slot_lag(price, 7)

    sma_global = global_price_mean_before_auction(
        index,
        price.to_numpy(dtype=float),
        auction_times,
        config.sma_window_days,
    )

    features = pd.DataFrame(index=index)
    features["sin_time_of_day"] = np.sin(2 * np.pi * hour_frac / 24.0)
    features["cos_time_of_day"] = np.cos(2 * np.pi * hour_frac / 24.0)
    features["sin_day_of_year"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["cos_day_of_year"] = np.cos(2 * np.pi * day_of_year / 365.25)
    features["weekday"] = local.weekday
    features["is_weekend"] = (local.weekday >= 5).astype(int)
    features["is_holiday_de"] = np.array(is_holiday, dtype=int)
    features["lag_price_1d"] = lag_1d
    features["lag_price_2d"] = lag_2d
    features["lag_price_7d"] = lag_7d
    features["rolling_mean_7d"] = rolling_mean_7d
    features["rolling_std_7d"] = rolling_std_7d
    features["price_sma_30d_global"] = sma_global

    return features[CALENDAR_AND_PRICE_FEATURE_COLUMNS], auction_times


def build_price_forecast_features(
    frame: pd.DataFrame,
    config: PriceForecastFeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """
    Feature-Matrix X, Ziel y, Auktionszeitpunkte je Zeile.

    ``frame`` muss ``price_eur_per_mwh`` und SMARD-Forecast-Spalten enthalten.
    Rows mit NaN in Features oder Ziel werden nicht automatisch gedroppt — das macht der Backtest.
    """
    if config is None:
        config = PriceForecastFeatureConfig()

    missing_forecast = [c for c in FORECAST_COLUMNS if c not in frame.columns]
    if missing_forecast:
        raise ValueError(f"Fehlende Forecast-Spalten: {missing_forecast}")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Fehlende Zielspalte: {TARGET_COLUMN}")

    price = frame[TARGET_COLUMN].sort_index()
    base_features, auction_times = build_calendar_and_price_lag_features(price, config)
    features = base_features.copy()

    for src, dst in FORECAST_COLUMNS.items():
        features[dst] = frame[src]

    extra = [c for c in FEATURE_COLUMNS if c not in CALENDAR_AND_PRICE_FEATURE_COLUMNS]
    return features[FEATURE_COLUMNS], price.rename("target"), auction_times
