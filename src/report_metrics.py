"""
Strategie-Vergleich für Outreach-Report (Oracle, Naive, Ridge-OM, HistGBM-OM).

Ein gemeinsames Dispatch-Fenster, einheitliche KPIs, JSON-Export für GitHub Pages.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from case_config import (
    config_forecast_dispatch_for_window,
    config_naive_for_window,
    config_oracle_for_window,
    load_case_config,
)
from data_loader import BERLIN, ProjectConfig, load_prices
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
from solver import solve

DEFAULT_DISPATCH_START = "2025-08-01"
DEFAULT_DISPATCH_END = "2025-09-30"
DEFAULT_FIRST_TEST_MONTH = "2025-08"
DEFAULT_LAST_TEST_MONTH = "2025-09"
DEFAULT_MIN_TRAIN_ROWS = 3_000

STRATEGY_ORDER = ("oracle", "naive", "ridge_open_meteo", "histgbm_open_meteo")


@dataclass(frozen=True)
class ReportWindow:
    dispatch_start: str
    dispatch_end: str
    first_test_month: str
    last_test_month: str


def _window_end_inclusive(dispatch_end: str) -> pd.Timestamp:
    return pd.Timestamp(dispatch_end, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


def _mask_window(index: pd.DatetimeIndex, start: str, end: str) -> pd.Series:
    end_inclusive = _window_end_inclusive(end)
    start_ts = pd.Timestamp(start, tz=BERLIN)
    return (index >= start_ts) & (index <= end_inclusive)


def _round_float(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def _economics_dict(economics: EconomicsResult, config: ProjectConfig) -> dict[str, Any]:
    return {
        "net_revenue_eur": _round_float(economics.net_revenue_eur, 0),
        "gross_revenue_eur": _round_float(economics.gross_revenue_eur, 0),
        "trading_costs_eur": _round_float(economics.trading_costs_eur, 0),
        "degradation_costs_eur": _round_float(economics.degradation_costs_eur, 0),
        "revenue_per_mw_per_year_eur": _round_float(economics.revenue_per_mw_per_year_eur, 0),
        "revenue_per_mwh_capacity_per_year_eur": _round_float(
            economics.revenue_per_mwh_capacity_per_year_eur, 0
        ),
        "full_equivalent_cycles": _round_float(economics.full_equivalent_cycles, 2),
        "energy_throughput_mwh": _round_float(economics.energy_throughput_mwh, 1),
        "negative_price_share_pct": _round_float(economics.negative_price_share_pct, 1),
        "avg_settlement_price_eur_per_mwh": _round_float(economics.avg_price_eur_per_mwh, 2),
        "dispatch_slots": int(len(economics.cashflow)),
        "battery_power_mw": config.battery.power_mw,
        "battery_capacity_mwh": config.battery.capacity_mwh,
    }


def _forecast_metrics_dict(forecast: pd.Series, actual: pd.Series) -> dict[str, Any]:
    aligned_f, aligned_a = forecast.align(actual, join="inner")
    mask = aligned_f.notna() & aligned_a.notna()
    f = aligned_f.loc[mask]
    a = aligned_a.loc[mask]
    if f.empty:
        return {"n_slots": 0}
    err = f - a
    return {
        "n_slots": int(len(f)),
        "mae_eur_per_mwh": _round_float(err.abs().mean()),
        "rmse_eur_per_mwh": _round_float(np.sqrt((err**2).mean())),
        "bias_eur_per_mwh": _round_float(err.mean()),
    }


def _monthly_net_revenue(cashflow: pd.DataFrame) -> dict[str, float]:
    if cashflow.empty:
        return {}
    months = cashflow.index.tz_convert(BERLIN).strftime("%Y-%m")
    grouped = cashflow.groupby(months)["net_revenue_eur"].sum()
    return {str(k): _round_float(v, 0) for k, v in grouped.items()}


def _battery_snapshot(config: ProjectConfig) -> dict[str, Any]:
    b = config.battery
    c = config.costs
    return {
        "capacity_mwh": b.capacity_mwh,
        "power_mw": b.power_mw,
        "efficiency_charge": b.efficiency_charge,
        "efficiency_discharge": b.efficiency_discharge,
        "cyclic_soc": b.cyclic_soc,
        "trading_fee_eur_per_mwh": c.trading_fee_eur_per_mwh,
        "degradation_cost_eur_per_mwh_throughput": c.degradation_cost_eur_per_mwh_throughput,
    }


def _run_oracle(
    data_dir: Path,
    window: ReportWindow,
) -> dict[str, Any]:
    config = config_oracle_for_window(window.dispatch_start, window.dispatch_end)
    price_data = load_prices(config, data_dir, verbose=False)
    dispatch = build_model(price_data.prices, config, dt_hours=price_data.dt_hours)
    result = solve(dispatch)
    economics = calculate_revenue(result, config)

    return {
        "id": "oracle",
        "label_de": "Oracle (Perfect Foresight)",
        "label_short_de": "Oracle",
        "is_causal": False,
        "forecast_source": None,
        "dispatch_method": "single_horizon_milp",
        "description_de": (
            "Theoretische Obergrenze: Optimierung auf realisierte DA-Preise des gesamten Fensters "
            "(Perfect Foresight). Nicht live handelbar."
        ),
        "economics": _economics_dict(economics, config),
        "forecast_metrics": None,
        "monthly_net_revenue_eur": _monthly_net_revenue(economics.cashflow),
        "solver_status": result.status,
    }


def _naive_config_for_window(data_dir: Path, window: ReportWindow):
    return config_naive_for_window(window.dispatch_start, window.dispatch_end)


def _run_naive(data_dir: Path, window: ReportWindow) -> dict[str, Any]:
    config, fc = _naive_config_for_window(data_dir, window)
    price_data = load_prices(config, data_dir, verbose=False)
    result, economics, forecast_used, _ = run_naive_forecast_backtest(
        config,
        price_data,
        fc,
        backtest_start=window.dispatch_start,
        backtest_end=window.dispatch_end,
    )
    actual = price_data.prices.reindex(forecast_used.index)
    return {
        "id": "naive",
        "label_de": "Naive Baseline",
        "label_short_de": "Naive",
        "is_causal": True,
        "forecast_source": "same_slot_mean_72h",
        "dispatch_method": "rolling_daily_milp",
        "description_de": (
            "Kausale Slot-Mittelprognose (72 h vor D-1 12:00), rollierender Tages-Dispatch, "
            "Abrechnung mit realen SMARD-Preisen."
        ),
        "economics": _economics_dict(economics, config),
        "forecast_metrics": _forecast_metrics_dict(forecast_used, actual),
        "monthly_net_revenue_eur": _monthly_net_revenue(economics.cashflow),
        "solver_status": result.status,
    }


def _forecast_dispatch_config(data_dir: Path, window: ReportWindow):
    return config_forecast_dispatch_for_window(window.dispatch_start, window.dispatch_end)


def _run_ml_open_meteo(
    data_dir: Path,
    window: ReportWindow,
    *,
    model: str,
    histgbm_max_iter: int = 400,
) -> dict[str, Any]:
    hourly_df = slice_hourly_regime(load_smard_combined_dataframe(data_dir))
    weather_df = load_de_weather_index(data_dir)

    wf_config_kwargs: dict[str, Any] = {
        "first_test_month": window.first_test_month,
        "last_test_month": window.last_test_month,
        "min_train_rows": DEFAULT_MIN_TRAIN_ROWS,
        "resolution_regime": "hourly",
    }

    if model == "ridge":
        bt_config = RidgePriceForecastBacktestConfig(**wf_config_kwargs)
        bt_result = run_ridge_open_meteo_price_forecast_backtest(hourly_df, weather_df, bt_config)
        strategy_id = "ridge_open_meteo"
        label_de = "Ridge + Open-Meteo"
        label_short = "Ridge-OM"
        description_de = (
            "Lineare Baseline auf kausalen Open-Meteo-Wetterfeatures (previous_day2) "
            "plus Kalender und Preis-Lags."
        )
    elif model == "histgbm":
        bt_config = HistGbmPriceForecastBacktestConfig(
            **wf_config_kwargs,
            max_iter=histgbm_max_iter,
        )
        bt_result = run_histgbm_open_meteo_price_forecast_backtest(hourly_df, weather_df, bt_config)
        strategy_id = "histgbm_open_meteo"
        label_de = "HistGradientBoosting + Open-Meteo"
        label_short = "HistGBM-OM"
        description_de = (
            "Nichtlineares Modell auf denselben kausalen Open-Meteo-Features wie Ridge — "
            "fängt Wetter-/Zeit-Interaktionen ab."
        )
    else:
        raise ValueError(f"Unbekanntes Modell: {model!r}")

    config = _forecast_dispatch_config(data_dir, window)
    dispatch_start = pd.Timestamp(window.dispatch_start, tz=BERLIN)
    dispatch_end_inclusive = _window_end_inclusive(window.dispatch_end)
    dispatch_mask = (bt_result.forecasts.index >= dispatch_start) & (
        bt_result.forecasts.index <= dispatch_end_inclusive
    )
    actual_dispatch = bt_result.actuals.loc[dispatch_mask]
    forecast_dispatch = bt_result.forecasts.loc[dispatch_mask]
    if actual_dispatch.empty:
        raise ValueError(
            f"Keine OOS-Prognosen im Dispatch-Fenster {window.dispatch_start}–{window.dispatch_end}."
        )

    from data_loader import PriceSeries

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
    actual_v = actual_dispatch.reindex(forecast_used.index)

    return {
        "id": strategy_id,
        "label_de": label_de,
        "label_short_de": label_short,
        "is_causal": True,
        "forecast_source": "open_meteo_previous_day2",
        "dispatch_method": "rolling_daily_milp",
        "description_de": description_de,
        "economics": _economics_dict(economics, config),
        "forecast_metrics": {
            "dispatch_window": _forecast_metrics_dict(forecast_used, actual_v),
            "oos_backtest_window": {
                "mae_eur_per_mwh": _round_float(bt_result.overall_mae),
                "rmse_eur_per_mwh": _round_float(bt_result.overall_rmse),
                "n_slots": int(len(bt_result.forecasts)),
                "test_months": [f.test_month for f in bt_result.fold_results],
            },
        },
        "monthly_net_revenue_eur": _monthly_net_revenue(economics.cashflow),
        "solver_status": result.status,
    }


def _build_comparison(strategies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    oracle = strategies["oracle"]["economics"]
    oracle_rev = oracle["revenue_per_mw_per_year_eur"]
    oracle_net = oracle["net_revenue_eur"]

    share_of_oracle: dict[str, float] = {}
    revenue_gap_eur_per_mw_year: dict[str, float] = {}
    net_revenue_gap_eur: dict[str, float] = {}

    ranking = sorted(
        STRATEGY_ORDER,
        key=lambda sid: strategies[sid]["economics"]["revenue_per_mw_per_year_eur"],
        reverse=True,
    )

    for sid in STRATEGY_ORDER:
        if sid == "oracle":
            continue
        rev = strategies[sid]["economics"]["revenue_per_mw_per_year_eur"]
        net = strategies[sid]["economics"]["net_revenue_eur"]
        share_of_oracle[sid] = _round_float(100.0 * rev / oracle_rev, 1) if oracle_rev else 0.0
        revenue_gap_eur_per_mw_year[sid] = _round_float(oracle_rev - rev, 0)
        net_revenue_gap_eur[sid] = _round_float(oracle_net - net, 0)

    naive_rev = strategies["naive"]["economics"]["revenue_per_mw_per_year_eur"]
    best_forecast_sid = max(
        ("ridge_open_meteo", "histgbm_open_meteo"),
        key=lambda s: strategies[s]["economics"]["revenue_per_mw_per_year_eur"],
    )
    best_forecast_rev = strategies[best_forecast_sid]["economics"]["revenue_per_mw_per_year_eur"]

    return {
        "ranking_by_revenue_per_mw_year": ranking,
        "share_of_oracle_pct": share_of_oracle,
        "gap_to_oracle_eur_per_mw_year": revenue_gap_eur_per_mw_year,
        "gap_to_oracle_net_revenue_eur": net_revenue_gap_eur,
        "forecast_vs_naive_delta_eur_per_mw_year": {
            "ridge_open_meteo": _round_float(
                strategies["ridge_open_meteo"]["economics"]["revenue_per_mw_per_year_eur"] - naive_rev, 0
            ),
            "histgbm_open_meteo": _round_float(
                strategies["histgbm_open_meteo"]["economics"]["revenue_per_mw_per_year_eur"] - naive_rev, 0
            ),
        },
        "best_forecast_strategy": best_forecast_sid,
        "naive_to_best_forecast_delta_eur_per_mw_year": _round_float(best_forecast_rev - naive_rev, 0),
    }


def _build_insights(strategies: dict[str, Any], comparison: dict[str, Any]) -> list[str]:
    naive_share = comparison["share_of_oracle_pct"]["naive"]
    return [
        "Persönliches Lern-Experiment: LP/MILP auf BESS-Day-Ahead mit SMARD- und Open-Meteo-Daten — kein fertiges Revenue-Produkt.",
        f"Naive erreicht ~{naive_share:.0f} % des Oracle-Erlöses: grobe Preis-Rangfolge reicht für viel Arbitrage, exakte Prognose weniger kritisch.",
        "ML verbessert MAE deutlich, Erlös vs. Naive nur moderat — anderes Forecast-Ziel (z. B. Spread) wäre sinnvoller als nächster Schritt.",
        "Für Projektentwicklung zählt Optimierung bei gegebenen Annahmen; die hier gebauten Forecast-Modelle sind explorativ und Nebensache.",
    ]


def build_report_metrics(
    data_dir: Path,
    window: ReportWindow | None = None,
    *,
    histgbm_max_iter: int = 400,
    verbose: bool = True,
) -> dict[str, Any]:
    """Alle vier Strategien berechnen und Report-Dict zurückgeben."""
    window = window or ReportWindow(
        dispatch_start=DEFAULT_DISPATCH_START,
        dispatch_end=DEFAULT_DISPATCH_END,
        first_test_month=DEFAULT_FIRST_TEST_MONTH,
        last_test_month=DEFAULT_LAST_TEST_MONTH,
    )

    if verbose:
        print(f"Report-Fenster: {window.dispatch_start} – {window.dispatch_end}")

    strategies: dict[str, dict[str, Any]] = {}

    if verbose:
        print("1/4 Oracle …")
    strategies["oracle"] = _run_oracle(data_dir, window)

    if verbose:
        print("2/4 Naive …")
    strategies["naive"] = _run_naive(data_dir, window)

    if verbose:
        print("3/4 Ridge Open-Meteo …")
    strategies["ridge_open_meteo"] = _run_ml_open_meteo(
        data_dir, window, model="ridge", histgbm_max_iter=histgbm_max_iter
    )

    if verbose:
        print("4/4 HistGBM Open-Meteo …")
    strategies["histgbm_open_meteo"] = _run_ml_open_meteo(
        data_dir, window, model="histgbm", histgbm_max_iter=histgbm_max_iter
    )

    comparison = _build_comparison(strategies)
    case_cfg = load_case_config()

    return {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "report_version": "1.0",
            "window": asdict(window),
            "battery_and_costs": _battery_snapshot(case_cfg),
            "oracle_note": "Oracle: cyclic_soc=true, Single-Horizon-MILP (im Code via case_config).",
            "forecast_note": (
                "Naive, Ridge-OM und HistGBM-OM: rolling_daily_milp, cyclic_soc=false "
                "(gleicher Anlagefall aus configs/default.yaml)."
            ),
            "settlement_prices": "SMARD DE-LU Day-Ahead (historisch)",
            "price_taker": True,
            "strategies_included": list(STRATEGY_ORDER),
            "strategies_excluded": [
                "ridge_smard_forecast_lookahead",
                "histgbm_smard_forecast_lookahead",
            ],
            "histgbm_max_iter": histgbm_max_iter,
        },
        "strategies": strategies,
        "comparison": comparison,
        "insights_de": _build_insights(strategies, comparison),
    }


def write_report_metrics_json(
    payload: dict[str, Any],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return output_path


def export_report_metrics(
    data_dir: Path,
    output_path: Path,
    window: ReportWindow | None = None,
    *,
    histgbm_max_iter: int = 400,
    verbose: bool = True,
) -> Path:
    payload = build_report_metrics(
        data_dir,
        window=window,
        histgbm_max_iter=histgbm_max_iter,
        verbose=verbose,
    )
    return write_report_metrics_json(payload, output_path)
