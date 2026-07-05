"""
Naive Day-Ahead-Preisprognose — gleicher Tages-Timestep, Mittel der letzten 72 h vor Auktion.

Für jeden Lieferzeitpunkt D (z.B. 2024-06-05 14:00):
  Auktion: D-1 um 12:00 (konfigurierbar)
  Fenster: [Auktion - 72h, Auktion)
  Prognose: Mittelwert der realisierten Preise am gleichen (Stunde, Minute) im Fenster
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import BERLIN


def warmup_load_start(
    backtest_start: str | pd.Timestamp,
    lookback_hours: int = 72,
    auction_hour: int = 12,
    auction_minute: int = 0,
) -> pd.Timestamp:
    """
    Frühester Ladestart, damit am ersten Backtest-Tag alle Slot-Prognosen vollständig sind.

    Für Liefertag D: Fenster [Auktion(D)−lookback, Auktion(D)).
    Wir laden ab Tagesbeginn des frühesten Fensterstarts am Backtest-Starttag.
    """
    day = pd.Timestamp(backtest_start, tz=BERLIN).normalize()
    auction = auction_time_for_delivery(day, auction_hour, auction_minute)
    window_start = auction - pd.Timedelta(hours=lookback_hours)
    return window_start.normalize()


def expected_samples_per_slot(lookback_hours: int = 72) -> int:
    """Bei 72h Lookback und täglichen gleichen Slots: genau 3 Tageswerte."""
    return lookback_hours // 24


def auction_time_for_delivery(
    delivery_ts: pd.Timestamp,
    auction_hour: int = 12,
    auction_minute: int = 0,
) -> pd.Timestamp:
    """Day-Ahead-Auktion am Vortag (D-1) für Liefertag D."""
    local = delivery_ts.tz_convert(BERLIN)
    delivery_day = local.normalize()
    return delivery_day - pd.Timedelta(days=1) + pd.Timedelta(
        hours=auction_hour, minutes=auction_minute
    )


def _same_clock_mask(index: pd.DatetimeIndex, hour: int, minute: int) -> np.ndarray:
    local = index.tz_convert(BERLIN)
    return (local.hour == hour) & (local.minute == minute)


def forecast_naive_same_slot_mean(
    actual: pd.Series,
    lookback_hours: int = 72,
    auction_hour: int = 12,
    auction_minute: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Naive Prognose: Mittelwert je Liefer-Slot über gleiche Uhrzeit im 72h-Fenster vor Auktion.

    Returns:
        forecast: Serie aligned mit actual.index (NaN wenn keine Samples)
        meta: Debug-Tabelle pro Lieferzeitpunkt
    """
    actual = actual.sort_index()
    if actual.empty:
        raise ValueError("Leere Preiszeitreihe.")

    forecast_values: list[float] = []
    meta_rows: list[dict] = []

    for delivery_ts, _ in actual.items():
        local_delivery = delivery_ts.tz_convert(BERLIN)
        auction_ts = auction_time_for_delivery(delivery_ts, auction_hour, auction_minute)
        window_start = auction_ts - pd.Timedelta(hours=lookback_hours)

        in_window = (actual.index >= window_start) & (actual.index < auction_ts)
        same_slot = _same_clock_mask(actual.index, local_delivery.hour, local_delivery.minute)
        sample_idx = actual.index[in_window & same_slot]
        samples = actual.loc[sample_idx]

        if len(samples) == 0:
            forecast_val = np.nan
        else:
            forecast_val = float(samples.mean())

        forecast_values.append(forecast_val)
        meta_rows.append(
            {
                "delivery_ts": delivery_ts,
                "auction_ts": auction_ts,
                "window_start": window_start,
                "window_end_exclusive": auction_ts,
                "hour": local_delivery.hour,
                "minute": local_delivery.minute,
                "n_samples": len(samples),
                "sample_timestamps": list(sample_idx),
                "sample_values": list(samples.values),
                "forecast_eur_per_mwh": forecast_val,
            }
        )

    forecast = pd.Series(forecast_values, index=actual.index, name="forecast_eur_per_mwh")
    meta = pd.DataFrame(meta_rows)
    return forecast, meta


def drop_leading_nan_forecasts(
    actual: pd.Series,
    forecast: pd.Series,
    dt_hours: np.ndarray,
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Entfernt Anfangspunkte ohne gültige Prognose (zu wenig Historie)."""
    valid = forecast.notna()
    if not valid.any():
        raise ValueError("Keine gültigen Prognosewerte im Zeitraum.")
    actual_v = actual.loc[valid]
    forecast_v = forecast.loc[valid]
    dt_v = dt_hours[valid.to_numpy()]
    return actual_v, forecast_v, dt_v
