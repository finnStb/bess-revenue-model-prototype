"""
Dispatch-Artefakte pro Strategie für den GitHub-Pages-Explorer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from case_config import (
    config_forecast_dispatch_for_window,
    config_naive_for_window,
    config_oracle_for_window,
)
from data_loader import BERLIN, PriceSeries, ProjectConfig, load_prices
from economics import EconomicsResult, calculate_revenue
from model import build_model
from naive_backtest import run_forecast_dispatch_backtest, run_naive_forecast_backtest
from open_meteo_de_weather_index import load_de_weather_index
from price_forecast_features import load_smard_combined_dataframe, slice_hourly_regime
from price_forecast_gbm import (
    HistGbmPriceForecastBacktestConfig,
    run_histgbm_open_meteo_price_forecast_backtest,
)
from price_forecast_ridge import (
    RidgePriceForecastBacktestConfig,
    run_ridge_open_meteo_price_forecast_backtest,
)
from report_metrics import (
    DEFAULT_MIN_TRAIN_ROWS,
    STRATEGY_ORDER,
    ReportWindow,
    _window_end_inclusive,
)
from solver import DispatchResult, solve


@dataclass
class StrategyDispatchBundle:
    strategy_id: str
    label_short: str
    dispatch_result: DispatchResult
    economics: EconomicsResult
    forecast_used: pd.Series | None
    config: ProjectConfig


def _dedupe_cashflow(cashflow: pd.DataFrame) -> pd.DataFrame:
    return cashflow[~cashflow.index.duplicated(keep="last")].sort_index()


def daily_net_revenue_series(cashflow: pd.DataFrame) -> pd.Series:
    cf = _dedupe_cashflow(cashflow)
    days = cf.index.tz_convert(BERLIN).normalize()
    return cf.groupby(days)["net_revenue_eur"].sum()


def daily_net_revenue_quantiles(cashflow: pd.DataFrame) -> dict[str, float | int]:
    daily = daily_net_revenue_series(cashflow)
    if daily.empty:
        return {"n_days": 0}
    return {
        "n_days": int(len(daily)),
        "q10": float(daily.quantile(0.10)),
        "q25": float(daily.quantile(0.25)),
        "q50": float(daily.quantile(0.50)),
        "q75": float(daily.quantile(0.75)),
        "q90": float(daily.quantile(0.90)),
    }


def _run_oracle_bundle(data_dir: Path, window: ReportWindow, label: str) -> StrategyDispatchBundle:
    config = config_oracle_for_window(window.dispatch_start, window.dispatch_end)
    price_data = load_prices(config, data_dir, verbose=False)
    dispatch = build_model(price_data.prices, config, dt_hours=price_data.dt_hours)
    result = solve(dispatch)
    economics = calculate_revenue(result, config)
    return StrategyDispatchBundle(
        strategy_id="oracle",
        label_short=label,
        dispatch_result=result,
        economics=economics,
        forecast_used=price_data.prices,
        config=config,
    )


def _run_naive_bundle(data_dir: Path, window: ReportWindow, label: str) -> StrategyDispatchBundle:
    config, fc = config_naive_for_window(window.dispatch_start, window.dispatch_end)
    price_data = load_prices(config, data_dir, verbose=False)
    result, economics, forecast_used, _ = run_naive_forecast_backtest(
        config,
        price_data,
        fc,
        backtest_start=window.dispatch_start,
        backtest_end=window.dispatch_end,
    )
    return StrategyDispatchBundle(
        strategy_id="naive",
        label_short=label,
        dispatch_result=result,
        economics=economics,
        forecast_used=forecast_used,
        config=config,
    )


def _run_ml_bundle(
    data_dir: Path,
    window: ReportWindow,
    *,
    model: str,
    label: str,
    histgbm_max_iter: int,
) -> StrategyDispatchBundle:
    hourly_df = slice_hourly_regime(load_smard_combined_dataframe(data_dir))
    weather_df = load_de_weather_index(data_dir)
    wf_kwargs: dict[str, Any] = {
        "first_test_month": window.first_test_month,
        "last_test_month": window.last_test_month,
        "min_train_rows": DEFAULT_MIN_TRAIN_ROWS,
        "resolution_regime": "hourly",
    }
    if model == "ridge":
        bt_config = RidgePriceForecastBacktestConfig(**wf_kwargs)
        bt_result = run_ridge_open_meteo_price_forecast_backtest(hourly_df, weather_df, bt_config)
        strategy_id = "ridge_open_meteo"
    else:
        bt_config = HistGbmPriceForecastBacktestConfig(**wf_kwargs, max_iter=histgbm_max_iter)
        bt_result = run_histgbm_open_meteo_price_forecast_backtest(hourly_df, weather_df, bt_config)
        strategy_id = "histgbm_open_meteo"

    config = config_forecast_dispatch_for_window(window.dispatch_start, window.dispatch_end)
    dispatch_start = pd.Timestamp(window.dispatch_start, tz=BERLIN)
    dispatch_end_inclusive = _window_end_inclusive(window.dispatch_end)
    dispatch_mask = (bt_result.forecasts.index >= dispatch_start) & (
        bt_result.forecasts.index <= dispatch_end_inclusive
    )
    actual_dispatch = bt_result.actuals.loc[dispatch_mask]
    forecast_dispatch = bt_result.forecasts.loc[dispatch_mask]
    price_data = PriceSeries(
        prices=actual_dispatch,
        dt_hours=np.ones(len(actual_dispatch)),
    )
    result, economics, forecast_used, _ = run_forecast_dispatch_backtest(
        config,
        price_data,
        forecast_dispatch,
        backtest_start=window.dispatch_start,
        backtest_end=window.dispatch_end,
    )
    return StrategyDispatchBundle(
        strategy_id=strategy_id,
        label_short=label,
        dispatch_result=result,
        economics=economics,
        forecast_used=forecast_used,
        config=config,
    )


def run_all_strategy_bundles(
    data_dir: Path,
    metrics: dict[str, Any],
) -> dict[str, StrategyDispatchBundle]:
    """Dispatch-Ergebnisse für alle vier Strategien (für interaktiven Explorer)."""
    meta = metrics["meta"]
    window = ReportWindow(**meta["window"])
    histgbm_max_iter = int(meta.get("histgbm_max_iter", 400))
    labels = {sid: metrics["strategies"][sid]["label_short_de"] for sid in STRATEGY_ORDER}

    bundles: dict[str, StrategyDispatchBundle] = {}
    bundles["oracle"] = _run_oracle_bundle(data_dir, window, labels["oracle"])
    bundles["naive"] = _run_naive_bundle(data_dir, window, labels["naive"])
    bundles["ridge_open_meteo"] = _run_ml_bundle(
        data_dir, window, model="ridge", label=labels["ridge_open_meteo"], histgbm_max_iter=histgbm_max_iter
    )
    bundles["histgbm_open_meteo"] = _run_ml_bundle(
        data_dir,
        window,
        model="histgbm",
        label=labels["histgbm_open_meteo"],
        histgbm_max_iter=histgbm_max_iter,
    )
    return bundles
