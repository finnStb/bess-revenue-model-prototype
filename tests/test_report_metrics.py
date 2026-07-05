"""Tests für Strategie-Report-Export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN  # noqa: E402
from open_meteo_de_weather_index import DEFAULT_START_DATE  # noqa: E402
from report_metrics import (  # noqa: E402
    STRATEGY_ORDER,
    ReportWindow,
    _build_comparison,
    _forecast_metrics_dict,
    write_report_metrics_json,
)


def _synthetic_prices(n_days: int = 90, start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=24 * n_days, freq="h", tz=BERLIN)
    rng = np.random.default_rng(1)
    price = 60 + 40 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 8, len(idx))
    return pd.DataFrame(
        {
            "price_eur_per_mwh": price,
            "forecast_solar_mw": np.clip(4000 * np.maximum(0, np.sin(np.pi * idx.hour / 12)), 0, None),
            "forecast_wind_onshore_mw": 2500 + rng.normal(0, 150, len(idx)),
            "forecast_wind_offshore_mw": 600 + rng.normal(0, 80, len(idx)),
            "forecast_load_mw": 11000 + rng.normal(0, 200, len(idx)),
            "forecast_residual_load_mw": 7000 + rng.normal(0, 180, len(idx)),
        },
        index=idx,
    )


def _synthetic_weather(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pv_ghi_idx": np.clip(180 + 120 * np.sin(np.pi * index.hour / 12), 0, None),
            "wind_onshore_speed_idx": 5.5 + np.random.default_rng(2).normal(0, 0.8, len(index)),
            "wind_offshore_speed_idx": 7.0 + np.random.default_rng(3).normal(0, 1.0, len(index)),
        },
        index=index,
    )


def test_forecast_metrics_dict():
    idx = pd.date_range("2025-01-01", periods=24, freq="h", tz=BERLIN)
    actual = pd.Series(np.linspace(50, 80, len(idx)), index=idx)
    forecast = actual + 3.0
    m = _forecast_metrics_dict(forecast, actual)
    assert m["n_slots"] == 24
    assert m["mae_eur_per_mwh"] == pytest.approx(3.0)
    assert m["bias_eur_per_mwh"] == pytest.approx(3.0)


def test_build_comparison_structure():
    strategies = {
        sid: {
            "economics": {
                "revenue_per_mw_per_year_eur": rev,
                "net_revenue_eur": rev * 10,
            }
        }
        for sid, rev in zip(
            STRATEGY_ORDER,
            [100_000, 90_000, 92_000, 93_000],
        )
    }
    comp = _build_comparison(strategies)
    assert comp["ranking_by_revenue_per_mw_year"][0] == "oracle"
    assert comp["share_of_oracle_pct"]["naive"] == pytest.approx(90.0)
    assert comp["best_forecast_strategy"] == "histgbm_open_meteo"


def test_write_report_metrics_json(tmp_path: Path):
    payload = {"meta": {"report_version": "1.0"}, "strategies": {}}
    out = write_report_metrics_json(payload, tmp_path / "metrics.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["meta"]["report_version"] == "1.0"


@pytest.mark.slow
def test_build_report_metrics_synthetic(monkeypatch):
    """Integration mit synthetischen Preisen (ohne echte SMARD/Open-Meteo-Dateien)."""
    from data_loader import PriceSeries
    from report_metrics import build_report_metrics

    prices = _synthetic_prices(n_days=220, start="2024-01-01")
    weather = _synthetic_weather(prices.index)
    weather = weather.loc[weather.index >= pd.Timestamp(DEFAULT_START_DATE, tz=BERLIN)]
    price_series = prices["price_eur_per_mwh"]

    def fake_load_prices(config, data_dir, verbose=True):
        start = pd.Timestamp(config.simulation.start, tz=BERLIN)
        end = (
            pd.Timestamp(config.simulation.end, tz=BERLIN)
            + pd.Timedelta(days=1)
            - pd.Timedelta(seconds=1)
        )
        sl = price_series.loc[(price_series.index >= start) & (price_series.index <= end)]
        return PriceSeries(prices=sl, dt_hours=np.ones(len(sl)))

    monkeypatch.setattr("report_metrics.load_prices", fake_load_prices)
    monkeypatch.setattr("report_metrics.load_smard_combined_dataframe", lambda _d: prices)
    monkeypatch.setattr("report_metrics.load_de_weather_index", lambda _d: weather)

    window = ReportWindow(
        dispatch_start="2024-06-01",
        dispatch_end="2024-07-15",
        first_test_month="2024-06",
        last_test_month="2024-07",
    )

    report = build_report_metrics(Path("."), window=window, histgbm_max_iter=30, verbose=False)
    assert set(report["strategies"]) == set(STRATEGY_ORDER)
    for sid in STRATEGY_ORDER:
        assert report["strategies"][sid]["economics"]["revenue_per_mw_per_year_eur"] > 0
    assert len(report["insights_de"]) >= 3
