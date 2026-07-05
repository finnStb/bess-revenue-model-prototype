"""Tests für naive Same-Slot-Forecast (72h-Fenster vor DA-Auktion)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN, resolve_smard_price_csv_path  # noqa: E402
from forecast import (  # noqa: E402
    auction_time_for_delivery,
    drop_leading_nan_forecasts,
    expected_samples_per_slot,
    forecast_naive_same_slot_mean,
    warmup_load_start,
)


def _hourly_prices(start: str, periods: int, value_fn) -> pd.Series:
    idx = pd.date_range(start, periods=periods, freq="h", tz=BERLIN)
    return pd.Series([value_fn(ts) for ts in idx], index=idx, name="price")


def test_auction_time_is_previous_day_noon():
    delivery = pd.Timestamp("2024-06-05 14:00", tz=BERLIN)
    auction = auction_time_for_delivery(delivery)
    assert auction == pd.Timestamp("2024-06-04 12:00", tz=BERLIN)


def test_window_is_72h_before_auction_exclusive():
    """Lieferung 2024-01-05 14:00 → Fenster [01-01 12:00, 01-04 12:00), genau 3×14:00-Samples."""
    prices = _hourly_prices("2024-01-01 00:00", periods=24 * 10, value_fn=lambda ts: float(ts.day * 100 + ts.hour))
    delivery = pd.Timestamp("2024-01-05 14:00", tz=BERLIN)

    forecast, meta = forecast_naive_same_slot_mean(prices, lookback_hours=72)
    row = meta.loc[meta["delivery_ts"] == delivery].iloc[0]

    assert row["auction_ts"] == pd.Timestamp("2024-01-04 12:00", tz=BERLIN)
    assert row["window_start"] == pd.Timestamp("2024-01-01 12:00", tz=BERLIN)
    assert row["window_end_exclusive"] == row["auction_ts"]
    assert row["n_samples"] == 3

    expected_ts = [
        pd.Timestamp("2024-01-01 14:00", tz=BERLIN),
        pd.Timestamp("2024-01-02 14:00", tz=BERLIN),
        pd.Timestamp("2024-01-03 14:00", tz=BERLIN),
    ]
    assert row["sample_timestamps"] == expected_ts

    expected_mean = np.mean([prices.loc[ts] for ts in expected_ts])
    assert forecast.loc[delivery] == pytest.approx(expected_mean)


def test_auction_timestamp_not_included():
    """Preis exakt zur Auktionszeit darf nicht ins Fenster fallen."""
    prices = _hourly_prices("2024-01-01 00:00", periods=24 * 8, value_fn=lambda ts: 1.0)
    delivery = pd.Timestamp("2024-01-05 12:00", tz=BERLIN)
    auction = auction_time_for_delivery(delivery)

    prices.loc[auction] = 999.0
    forecast, meta = forecast_naive_same_slot_mean(prices, lookback_hours=72)
    row = meta.loc[meta["delivery_ts"] == delivery].iloc[0]

    assert auction not in row["sample_timestamps"]
    assert 999.0 not in row["sample_values"]
    assert forecast.loc[delivery] == pytest.approx(1.0)


def test_insufficient_history_is_nan():
    """Zu wenig Historie → NaN; ab genug Fensterfüllung gültiger Mittelwert."""
    prices = _hourly_prices("2024-01-01 00:00", periods=24 * 5, value_fn=lambda ts: 10.0)
    forecast, meta = forecast_naive_same_slot_mean(prices, lookback_hours=72)

    delivery_early = pd.Timestamp("2024-01-02 14:00", tz=BERLIN)
    assert np.isnan(forecast.loc[delivery_early])
    assert meta.loc[meta["delivery_ts"] == delivery_early, "n_samples"].iloc[0] == 0

    delivery_late = pd.Timestamp("2024-01-05 14:00", tz=BERLIN)
    assert forecast.loc[delivery_late] == pytest.approx(10.0)
    assert meta.loc[meta["delivery_ts"] == delivery_late, "n_samples"].iloc[0] == 3


def test_drop_leading_nan_forecasts():
    prices = _hourly_prices("2024-01-01 00:00", periods=24 * 5, value_fn=lambda ts: float(ts.hour))
    forecast, _ = forecast_naive_same_slot_mean(prices, lookback_hours=72)
    dt = np.ones(len(prices))

    actual_v, forecast_v, dt_v = drop_leading_nan_forecasts(prices, forecast, dt)

    assert forecast_v.isna().sum() == 0
    assert len(actual_v) == len(forecast_v) == len(dt_v)
    assert actual_v.index[0] == forecast_v.index[0]
    assert actual_v.index[0] > prices.index[0]


def test_empty_series_raises():
    with pytest.raises(ValueError, match="Leere"):
        forecast_naive_same_slot_mean(pd.Series(dtype=float))


def test_warmup_load_start_for_june_first():
    ws = warmup_load_start("2024-06-01", lookback_hours=72)
    assert ws == pd.Timestamp("2024-05-28 00:00", tz=BERLIN)


def test_backtest_start_has_full_samples_when_warmup_loaded():
    """Mit Warmup ab warmup_load_start haben alle Slots am Backtest-Start 3 Samples."""
    backtest_start = "2024-06-01"
    load_start = warmup_load_start(backtest_start, lookback_hours=72)
    hours = int((pd.Timestamp("2024-06-07", tz=BERLIN) - load_start).total_seconds() // 3600) + 24
    prices = _hourly_prices(load_start.strftime("%Y-%m-%d %H:%M"), hours, value_fn=lambda ts: float(ts.hour))

    forecast, meta = forecast_naive_same_slot_mean(prices, lookback_hours=72)
    bt_start = pd.Timestamp(backtest_start, tz=BERLIN)
    bt_end = bt_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    day_meta = meta.loc[(meta["delivery_ts"] >= bt_start) & (meta["delivery_ts"] <= bt_end)]

    expected_n = expected_samples_per_slot(72)
    assert not day_meta.empty
    assert day_meta["n_samples"].min() == expected_n
    assert day_meta["n_samples"].max() == expected_n
    assert forecast.loc[bt_start:bt_end].notna().all()


def test_sliced_data_without_warmup_has_incomplete_forecast():
    """Ohne Warmup-Historie sind Prognosen am Backtest-Start unvollständig (Bug-Regression)."""
    backtest_only = _hourly_prices("2024-06-01 00:00", 24 * 3, value_fn=lambda ts: 50.0)
    forecast, meta = forecast_naive_same_slot_mean(backtest_only, lookback_hours=72)
    bt_start = pd.Timestamp("2024-06-01", tz=BERLIN)
    day_meta = meta.loc[meta["delivery_ts"].dt.normalize() == bt_start.normalize()]
    assert day_meta["n_samples"].max() < expected_samples_per_slot(72)


def test_drop_all_nan_raises():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz=BERLIN)
    prices = pd.Series([1.0, 2.0, 3.0], index=idx)
    forecast = pd.Series([np.nan, np.nan, np.nan], index=idx)
    dt = np.ones(3)
    with pytest.raises(ValueError, match="Keine gültigen"):
        drop_leading_nan_forecasts(prices, forecast, dt)


def test_resolve_smard_price_csv_prefers_covering_modern_file(tmp_path: Path) -> None:
    old = tmp_path / "smard_day_ahead_DE-LU_quarterhour_2020-01-01_2026-07-01.csv"
    new = tmp_path / "smard_day_ahead_DE-LU_2020-01-01_2026-07-04.csv"
    short = tmp_path / "smard_day_ahead_DE-LU_2025-09-28_2025-10-03.csv"
    for path in (old, new, short):
        path.write_text("timestamp,price_eur_per_mwh\n", encoding="utf-8")

    resolved = resolve_smard_price_csv_path(
        tmp_path,
        "auto",
        sim_start="2026-05-01",
        sim_end="2026-06-01",
    )
    assert resolved == new


def test_resolve_smard_price_csv_falls_back_when_config_missing(tmp_path: Path) -> None:
    path = tmp_path / "smard_day_ahead_DE-LU_2020-01-01_2026-07-04.csv"
    path.write_text("timestamp,price_eur_per_mwh\n", encoding="utf-8")

    resolved = resolve_smard_price_csv_path(
        tmp_path,
        "smard_day_ahead_DE-LU_2020-01-01_2026-07-01.csv",
    )
    assert resolved == path
