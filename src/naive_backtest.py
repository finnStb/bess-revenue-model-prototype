"""Rolling Day-Ahead-Backtest mit Forecast-Optimierung und Abrechnung zu echten Preisen.

Implizite Annahme (Price-Taker): Alle vom MILP geplanten MW pro Slot werden zum
historischen DA-Clearingpreis zugeteilt. Gebotskurven und Nicht-Clearing werden
nicht modelliert. Siehe agent_memory/knowledge/backtesting_modes.md.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from data_loader import BERLIN, ForecastConfig, PriceSeries, ProjectConfig
from economics import EconomicsResult, calculate_revenue
from forecast import forecast_naive_same_slot_mean, warmup_load_start
from model import build_model
from solver import DispatchResult, solve


def _delivery_days(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    local = index.tz_convert("Europe/Berlin")
    days = pd.Series(local.normalize(), index=index).unique()
    return sorted(days)


def run_forecast_dispatch_backtest(
    config: ProjectConfig,
    price_data: PriceSeries,
    forecast: pd.Series,
    backtest_start: str | pd.Timestamp | None = None,
    backtest_end: str | pd.Timestamp | None = None,
    forecast_meta: pd.DataFrame | None = None,
) -> tuple[DispatchResult, EconomicsResult, pd.Series, pd.DataFrame | None]:
    """
    Rollierender Tages-Backtest: MILP auf ``forecast``, Abrechnung mit ``price_data.prices``.

    ``forecast`` muss auf ``price_data.prices.index`` alignierbar sein (NaN = Tag wird übersprungen).
    Price-Taker-Annahme: alle geplanten MW clearen zum DA-Preis (siehe Modul-Docstring).
    """
    actual = price_data.prices
    dt_all = price_data.dt_hours
    forecast = forecast.reindex(actual.index)

    bt_start = pd.Timestamp(backtest_start or config.simulation.start, tz=BERLIN)
    bt_end = pd.Timestamp(backtest_end or config.simulation.end, tz=BERLIN)
    bt_end_inclusive = bt_end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    bt_mask = (actual.index >= bt_start) & (actual.index <= bt_end_inclusive)
    bt_forecast = forecast.loc[bt_mask]
    if bt_forecast.empty:
        raise ValueError(f"Keine Preisdaten im Backtest-Zeitraum {bt_start.date()}–{bt_end.date()}.")
    if bt_forecast.isna().all():
        raise ValueError("Keine gültigen Prognosewerte im Backtest-Zeitraum.")

    days = _delivery_days(actual.index)
    days = [d for d in days if bt_start.normalize() <= d <= bt_end.normalize()]
    if not days:
        raise ValueError("Keine Liefertage im Backtest-Zeitraum.")

    charge_parts: list[pd.Series] = []
    discharge_parts: list[pd.Series] = []
    export_parts: list[pd.Series] = []
    import_parts: list[pd.Series] = []
    actual_parts: list[pd.Series] = []
    forecast_parts: list[pd.Series] = []
    dt_parts: list[np.ndarray] = []
    soc_segments: list[pd.Series] = []

    current_soc_mwh = config.battery.initial_soc_mwh

    for day in days:
        local_index = actual.index.tz_convert("Europe/Berlin")
        day_mask = local_index.normalize() == day
        if not day_mask.any():
            continue

        day_actual = actual.loc[day_mask]
        day_forecast = forecast.loc[day_mask]
        day_dt = dt_all[np.asarray(day_mask)]

        if day_forecast.isna().any():
            continue

        day_config = replace(config, battery=replace(config.battery, cyclic_soc=False))
        dispatch = build_model(
            day_forecast,
            day_config,
            dt_hours=day_dt,
            initial_soc_mwh=current_soc_mwh,
            cyclic_soc=False,
        )
        day_result = solve(dispatch)

        current_soc_mwh = float(day_result.soc_mwh.iloc[-1])

        charge_parts.append(day_result.charge_mw)
        discharge_parts.append(day_result.discharge_mw)
        export_parts.append(day_result.grid_export_mw)
        import_parts.append(day_result.grid_import_mw)
        actual_parts.append(day_actual)
        forecast_parts.append(day_forecast)
        dt_parts.append(day_dt)
        if not soc_segments:
            soc_segments.append(day_result.soc_mwh)
        else:
            soc_segments.append(day_result.soc_mwh.iloc[1:])

    if not charge_parts:
        raise ValueError("Kein einziger Liefertag konnte optimiert werden.")

    merged_result = DispatchResult(
        status="Optimal",
        objective_eur=0.0,
        charge_mw=pd.concat(charge_parts).sort_index(),
        discharge_mw=pd.concat(discharge_parts).sort_index(),
        soc_mwh=pd.concat(soc_segments).sort_index(),
        grid_export_mw=pd.concat(export_parts).sort_index(),
        grid_import_mw=pd.concat(import_parts).sort_index(),
        prices=pd.concat(actual_parts).sort_index(),
        dt_hours=np.concatenate(dt_parts),
    )

    economics = calculate_revenue(merged_result, config, settlement_prices=merged_result.prices)
    forecast_series = pd.concat(forecast_parts).sort_index()
    if forecast_meta is not None:
        meta_out = forecast_meta.loc[forecast_meta["delivery_ts"].isin(merged_result.prices.index)].copy()
    else:
        meta_out = None

    return merged_result, economics, forecast_series, meta_out


def run_naive_forecast_backtest(
    config: ProjectConfig,
    price_data: PriceSeries,
    forecast_cfg: ForecastConfig,
    backtest_start: str | pd.Timestamp | None = None,
    backtest_end: str | pd.Timestamp | None = None,
) -> tuple[DispatchResult, EconomicsResult, pd.Series, pd.DataFrame]:
    """
    Pro Liefertag: optimiere auf Prognose, rechnere mit tatsächlichen DA-Preisen ab.
    SoC wird von Tag zu Tag übertragen (kein täglicher Zyklus-Zwang).

    price_data muss Warmup-Historie VOR backtest_start enthalten (siehe warmup_load_start).
    Nur Tage im Intervall [backtest_start, backtest_end] werden optimiert und ausgewertet.
    """
    actual = price_data.prices
    bt_start = pd.Timestamp(backtest_start or config.simulation.start, tz=BERLIN)
    bt_end_inclusive = (
        pd.Timestamp(backtest_end or config.simulation.end, tz=BERLIN)
        + pd.Timedelta(days=1)
        - pd.Timedelta(seconds=1)
    )

    forecast, meta = forecast_naive_same_slot_mean(
        actual,
        lookback_hours=forecast_cfg.lookback_hours,
        auction_hour=forecast_cfg.auction_hour,
        auction_minute=forecast_cfg.auction_minute,
    )

    bt_forecast = forecast.loc[(actual.index >= bt_start) & (actual.index <= bt_end_inclusive)]
    if bt_forecast.empty:
        raise ValueError(
            f"Keine Preisdaten im Backtest-Zeitraum "
            f"{bt_start.date()}–{pd.Timestamp(backtest_end or config.simulation.end, tz=BERLIN).date()}."
        )
    if bt_forecast.isna().any():
        n_nan = int(bt_forecast.isna().sum())
        first_bad = bt_forecast[bt_forecast.isna()].index[0]
        warmup = warmup_load_start(
            bt_start,
            forecast_cfg.lookback_hours,
            forecast_cfg.auction_hour,
            forecast_cfg.auction_minute,
        )
        raise ValueError(
            f"Prognose am Backtest-Start unvollständig ({n_nan} NaN, erstes: {first_bad}). "
            f"Lade Historie ab {warmup.date()} (warmup_load_start)."
        )

    result, economics, forecast_series, forecast_meta = run_forecast_dispatch_backtest(
        config,
        price_data,
        forecast,
        backtest_start=backtest_start,
        backtest_end=backtest_end,
        forecast_meta=meta,
    )
    assert forecast_meta is not None
    return result, economics, forecast_series, forecast_meta
