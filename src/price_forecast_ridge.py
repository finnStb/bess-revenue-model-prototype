"""
Ridge-Regression für Day-Ahead-Preisprognose mit Walk-forward-Backtest.

Feature-Kausalität
------------------
- **Strikt kausal (D-1 12:00):** Kalender, Preis-Lags/Rolling/SMA
- **Lookahead-Experiment:** SMARD Wind/PV/Last (`public_system_forecast_proxy`, ÜNB ~18:00 D-1)

Siehe ``agent_memory/decisions.md`` (SMARD forecast timing) und ``price_forecast_features.py``.

Warum Ridge (erstes Modell)?
----------------------------
- **Erklärbarkeit**: Vorzeichen und relative Gewichte der Features sind direkt lesbar.
- **Wenig Datenfraß**: Bei ~50k stündlichen Slots und ~18 Features kein Deep Learning nötig.
- **Stabile Baseline**: L2-Regularisierung reduziert Varianz bei korrelierten Forecasts + Lags.
- **Schnelle Iteration**: Fit pro Fold in Sekunden — gut für Prototyp und Vergleich mit späterem GBM/MLP.

Warum noch kein ElasticNet / LightGBM / MLP?
-------------------------------------------
- ElasticNet: sinnvoll wenn viele Features korreliert — Ridge reicht als interpretierbare Baseline.
- GBM: siehe `price_forecast_gbm.py` (HistGradientBoostingRegressor).
- MLP: optional später.

Open-Meteo
----------
``run_ridge_open_meteo_price_forecast_backtest`` — kausale Wetter-Features (previous_day2),
gleiche Pipeline wie HistGBM Open-Meteo.

Auflösung
---------
Standard: **nur stündliche Ära** (Liefertag < 2025-10-01). Stündlich und 15-min in einem
linearen Modell zu mischen verzerrt Kalender-Encoding und Lag-Geometrie. 15-min-Backtest
kommt als separater Block / späteres Modell.

Train/Test
----------
Expanding Window, **monatliche Test-Folds**. Pro Fold:
  Train: alle Zeilen mit ``auction_ts < test_month_start``
  Test:  alle Liefer-Slots im Testmonat
→ strikt keine Überlappung auf Preis-Features; SMARD-Forecasts = dokumentiertes Lookahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from price_forecast_features import FEATURE_COLUMNS
from price_forecast_walkforward import (
    FoldMetrics,
    WalkForwardPriceForecastConfig,
    compute_fold_metrics,
    fold_metrics_to_dataframe,
    iter_test_months,
    prepare_walkforward_frames,
)

DEFAULT_RIDGE_ALPHAS = np.logspace(-2, 4, 30)


@dataclass(frozen=True)
class RidgePriceForecastBacktestConfig(WalkForwardPriceForecastConfig):
    ridge_alphas: np.ndarray | None = None


@dataclass
class RidgeFoldResult:
    test_month: str
    train_rows: int
    test_rows: int
    mae: float
    rmse: float
    best_alpha: float
    r2: float

    @classmethod
    def from_fold_metrics(cls, metrics: FoldMetrics, best_alpha: float) -> RidgeFoldResult:
        return cls(
            test_month=metrics.test_month,
            train_rows=metrics.train_rows,
            test_rows=metrics.test_rows,
            mae=metrics.mae,
            rmse=metrics.rmse,
            best_alpha=best_alpha,
            r2=metrics.r2,
        )


@dataclass
class RidgePriceForecastBacktestResult:
    forecasts: pd.Series
    actuals: pd.Series
    fold_results: list[RidgeFoldResult]
    coefficients: pd.DataFrame
    feature_config: object
    resolution_regime: str
    feature_frame: pd.DataFrame

    @property
    def overall_mae(self) -> float:
        err = self.forecasts - self.actuals
        return float(err.abs().mean())

    @property
    def overall_rmse(self) -> float:
        err = self.forecasts - self.actuals
        return float(np.sqrt((err**2).mean()))


def _make_pipeline(alphas: np.ndarray) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas, cv=None)),
        ]
    )


def _run_ridge_walkforward_backtest(
    features: pd.DataFrame,
    target: pd.Series,
    auction_times: pd.Series,
    config: RidgePriceForecastBacktestConfig,
    feature_columns: list[str],
    feature_config: object,
    resolution_regime: str,
) -> RidgePriceForecastBacktestResult:
    alphas = config.ridge_alphas if config.ridge_alphas is not None else DEFAULT_RIDGE_ALPHAS
    folds = iter_test_months(config.first_test_month, config.last_test_month)

    forecast_parts: list[pd.Series] = []
    actual_parts: list[pd.Series] = []
    fold_results: list[RidgeFoldResult] = []
    coef_rows: list[dict] = []

    for test_start, test_end, month_label in folds:
        train_mask = auction_times < test_start
        test_mask = (features.index >= test_start) & (features.index <= test_end)

        if train_mask.sum() < config.min_train_rows or test_mask.sum() == 0:
            continue

        x_train = features.loc[train_mask]
        y_train = target.loc[train_mask]
        x_test = features.loc[test_mask]
        y_test = target.loc[test_mask]

        if train_mask.any() and test_mask.any():
            assert auction_times[train_mask].max() < test_start
            assert features.index[test_mask].min() >= test_start

        model = _make_pipeline(alphas)
        model.fit(x_train, y_train)
        y_hat = pd.Series(model.predict(x_test), index=x_test.index, name="forecast")

        mae, rmse, r2 = compute_fold_metrics(y_test, y_hat)

        ridge = model.named_steps["ridge"]
        coef_row = {"test_month": month_label, "alpha": float(ridge.alpha_)}
        for name, coef in zip(feature_columns, ridge.coef_):
            coef_row[name] = float(coef)
        coef_rows.append(coef_row)

        fold_results.append(
            RidgeFoldResult.from_fold_metrics(
                FoldMetrics(
                    test_month=month_label,
                    train_rows=int(len(x_train)),
                    test_rows=int(len(x_test)),
                    mae=mae,
                    rmse=rmse,
                    r2=r2,
                ),
                best_alpha=float(ridge.alpha_),
            )
        )
        forecast_parts.append(y_hat)
        actual_parts.append(y_test)

    if not forecast_parts:
        raise ValueError(
            "Keine gültigen Backtest-Folds — Zeitraum, min_train_rows oder Feature-Warmup prüfen."
        )

    return RidgePriceForecastBacktestResult(
        forecasts=pd.concat(forecast_parts).sort_index(),
        actuals=pd.concat(actual_parts).sort_index(),
        fold_results=fold_results,
        coefficients=pd.DataFrame(coef_rows),
        feature_config=feature_config,
        resolution_regime=resolution_regime,
        feature_frame=features,
    )


def run_ridge_price_forecast_backtest(
    frame: pd.DataFrame,
    config: RidgePriceForecastBacktestConfig,
) -> RidgePriceForecastBacktestResult:
    """
    Walk-forward Ridge-Backtest auf SMARD-Kombidaten.

    ``frame``: volle SMARD-Zeitreihe (wird nach ``resolution_regime`` geschnitten).
    """
    features, target, auction_times, feature_cfg = prepare_walkforward_frames(frame, config)
    return _run_ridge_walkforward_backtest(
        features,
        target,
        auction_times,
        config,
        feature_columns=FEATURE_COLUMNS,
        feature_config=feature_cfg,
        resolution_regime=config.resolution_regime,
    )


def run_ridge_open_meteo_price_forecast_backtest(
    price_frame: pd.DataFrame,
    weather_index: pd.DataFrame,
    config: RidgePriceForecastBacktestConfig,
) -> RidgePriceForecastBacktestResult:
    """Open-Meteo previous_day2 — kausal für D-1 12:00."""
    from price_forecast_features_open_meteo import (
        OPEN_METEO_FEATURE_COLUMNS,
        prepare_open_meteo_walkforward_frames,
    )

    features, target, auction_times, feature_cfg = prepare_open_meteo_walkforward_frames(
        price_frame, weather_index, config
    )
    return _run_ridge_walkforward_backtest(
        features,
        target,
        auction_times,
        config,
        feature_columns=OPEN_METEO_FEATURE_COLUMNS,
        feature_config=feature_cfg,
        resolution_regime=config.resolution_regime,
    )


def backtest_summary_table(result: RidgePriceForecastBacktestResult) -> pd.DataFrame:
    return fold_metrics_to_dataframe(
        [
            FoldMetrics(
                test_month=f.test_month,
                train_rows=f.train_rows,
                test_rows=f.test_rows,
                mae=f.mae,
                rmse=f.rmse,
                r2=f.r2,
            )
            for f in result.fold_results
        ],
        extra_columns={"alpha": [f.best_alpha for f in result.fold_results]},
    )
