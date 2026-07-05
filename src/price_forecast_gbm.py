"""
HistGradientBoosting für Day-Ahead-Preisprognose — Walk-forward-Backtest.

Varianten:
- SMARD-Forecast-Features (``run_histgbm_price_forecast_backtest``) — Lookahead-Proxy
- Open-Meteo previous_day2 (``run_histgbm_open_meteo_price_forecast_backtest``) — kausal für D-1 12:00
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from price_forecast_features import FEATURE_COLUMNS as SMARD_FEATURE_COLUMNS
from price_forecast_walkforward import (
    FoldMetrics,
    WalkForwardPriceForecastConfig,
    compute_fold_metrics,
    fold_metrics_to_dataframe,
    iter_test_months,
    prepare_walkforward_frames,
)


@dataclass(frozen=True)
class HistGbmPriceForecastBacktestConfig(WalkForwardPriceForecastConfig):
    max_iter: int = 400
    max_depth: int = 8
    learning_rate: float = 0.08
    min_samples_leaf: int = 30
    l2_regularization: float = 1.0
    early_stopping: bool = True
    validation_fraction: float = 0.1
    random_state: int = 42


@dataclass
class HistGbmPriceForecastBacktestResult:
    forecasts: pd.Series
    actuals: pd.Series
    fold_results: list[FoldMetrics]
    fold_n_iter: pd.DataFrame
    last_fold_permutation_importance: pd.Series | None
    feature_config: object
    resolution_regime: str
    feature_frame: pd.DataFrame
    model_config: HistGbmPriceForecastBacktestConfig

    @property
    def overall_mae(self) -> float:
        err = self.forecasts - self.actuals
        return float(err.abs().mean())

    @property
    def overall_rmse(self) -> float:
        err = self.forecasts - self.actuals
        return float(np.sqrt((err**2).mean()))


def _make_histgbm(config: HistGbmPriceForecastBacktestConfig) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=config.max_iter,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        early_stopping=config.early_stopping,
        validation_fraction=config.validation_fraction,
        random_state=config.random_state,
    )


def _permutation_importance_series(
    model: HistGradientBoostingRegressor,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    random_state: int,
    feature_columns: list[str],
    max_rows: int = 3_000,
    n_repeats: int = 5,
) -> pd.Series:
    if len(x) > max_rows:
        sample_idx = x.sample(n=max_rows, random_state=random_state).index
        x_eval = x.loc[sample_idx]
        y_eval = y.loc[sample_idx]
    else:
        x_eval = x
        y_eval = y
    perm = permutation_importance(
        model,
        x_eval,
        y_eval,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return pd.Series(perm.importances_mean, index=feature_columns, name="permutation_importance")


def run_histgbm_walkforward_backtest(
    features: pd.DataFrame,
    target: pd.Series,
    auction_times: pd.DatetimeIndex,
    config: HistGbmPriceForecastBacktestConfig,
    *,
    feature_columns: list[str],
    feature_config: object,
    resolution_regime: str,
) -> HistGbmPriceForecastBacktestResult:
    folds = iter_test_months(config.first_test_month, config.last_test_month)

    forecast_parts: list[pd.Series] = []
    actual_parts: list[pd.Series] = []
    fold_results: list[FoldMetrics] = []
    n_iter_rows: list[dict] = []
    last_model: HistGradientBoostingRegressor | None = None
    last_x_train: pd.DataFrame | None = None
    last_y_train: pd.Series | None = None

    for test_start, test_end, month_label in folds:
        train_mask = auction_times < test_start
        test_mask = (features.index >= test_start) & (features.index <= test_end)

        if train_mask.sum() < config.min_train_rows or test_mask.sum() == 0:
            continue

        x_train = features.loc[train_mask].sort_index()
        y_train = target.loc[train_mask].sort_index()
        x_test = features.loc[test_mask]
        y_test = target.loc[test_mask]

        if train_mask.any() and test_mask.any():
            assert auction_times[train_mask].max() < test_start
            assert features.index[test_mask].min() >= test_start

        model = _make_histgbm(config)
        model.fit(x_train, y_train)
        y_hat = pd.Series(model.predict(x_test), index=x_test.index, name="forecast")

        mae, rmse, r2 = compute_fold_metrics(y_test, y_hat)

        n_iter_rows.append({"test_month": month_label, "n_iter": int(model.n_iter_)})
        last_model = model
        last_x_train = x_train
        last_y_train = y_train

        fold_results.append(
            FoldMetrics(
                test_month=month_label,
                train_rows=int(len(x_train)),
                test_rows=int(len(x_test)),
                mae=mae,
                rmse=rmse,
                r2=r2,
            )
        )
        forecast_parts.append(y_hat)
        actual_parts.append(y_test)

    if not forecast_parts or last_model is None or last_x_train is None or last_y_train is None:
        raise ValueError(
            "Keine gültigen Backtest-Folds — Zeitraum, min_train_rows oder Feature-Warmup prüfen."
        )

    perm_imp = _permutation_importance_series(
        last_model,
        last_x_train,
        last_y_train,
        random_state=config.random_state,
        feature_columns=feature_columns,
    )

    return HistGbmPriceForecastBacktestResult(
        forecasts=pd.concat(forecast_parts).sort_index(),
        actuals=pd.concat(actual_parts).sort_index(),
        fold_results=fold_results,
        fold_n_iter=pd.DataFrame(n_iter_rows),
        last_fold_permutation_importance=perm_imp,
        feature_config=feature_config,
        resolution_regime=resolution_regime,
        feature_frame=features,
        model_config=config,
    )


def run_histgbm_price_forecast_backtest(
    frame: pd.DataFrame,
    config: HistGbmPriceForecastBacktestConfig,
) -> HistGbmPriceForecastBacktestResult:
    """SMARD-Forecast-Features (Lookahead-Proxy)."""
    features, target, auction_times, feature_cfg = prepare_walkforward_frames(frame, config)
    return run_histgbm_walkforward_backtest(
        features,
        target,
        auction_times,
        config,
        feature_columns=SMARD_FEATURE_COLUMNS,
        feature_config=feature_cfg,
        resolution_regime=config.resolution_regime,
    )


def run_histgbm_open_meteo_price_forecast_backtest(
    price_frame: pd.DataFrame,
    weather_index: pd.DataFrame,
    config: HistGbmPriceForecastBacktestConfig,
) -> HistGbmPriceForecastBacktestResult:
    """Open-Meteo previous_day2 — kausal für D-1 12:00."""
    from price_forecast_features_open_meteo import (
        OPEN_METEO_FEATURE_COLUMNS,
        prepare_open_meteo_walkforward_frames,
    )

    features, target, auction_times, feature_cfg = prepare_open_meteo_walkforward_frames(
        price_frame, weather_index, config
    )
    return run_histgbm_walkforward_backtest(
        features,
        target,
        auction_times,
        config,
        feature_columns=OPEN_METEO_FEATURE_COLUMNS,
        feature_config=feature_cfg,
        resolution_regime=config.resolution_regime,
    )


def backtest_summary_table(result: HistGbmPriceForecastBacktestResult) -> pd.DataFrame:
    n_iter_by_month = dict(zip(result.fold_n_iter["test_month"], result.fold_n_iter["n_iter"]))
    n_iters = [int(n_iter_by_month[f.test_month]) for f in result.fold_results]
    return fold_metrics_to_dataframe(result.fold_results, extra_columns={"n_iter": n_iters})
