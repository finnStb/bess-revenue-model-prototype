"""Tests für Open-Meteo DE-Wetterindex-Aggregation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from data_loader import BERLIN  # noqa: E402
from open_meteo_de_weather_index import INDEX_COLUMNS, aggregate_location_frame  # noqa: E402


def _synthetic_locations(n_hours: int = 48) -> pd.DataFrame:
    idx = pd.date_range("2024-06-01", periods=n_hours, freq="h", tz=BERLIN)
    rows = []
    for anchor in ("freiburg", "husum", "helgoland"):
        ghi = 200 + 100 * np.sin(2 * np.pi * idx.hour / 24)
        wind = 5 + 3 * np.sin(2 * np.pi * idx.hour / 24 + 1)
        for ts, g, w in zip(idx, ghi, wind):
            rows.append({"timestamp": ts, "anchor": anchor, "ghi_wm2": g, "wind_ms": w})
    return pd.DataFrame(rows)


def test_aggregate_produces_index_columns():
    loc = _synthetic_locations()
    idx = aggregate_location_frame(loc)
    assert list(idx.columns) == INDEX_COLUMNS
    assert len(idx) == 48


def test_onshore_offshore_power_is_cubed_per_anchor():
    ts = pd.Timestamp("2024-06-01", tz=BERLIN)
    loc = pd.DataFrame(
        [
            {"timestamp": ts, "anchor": "husum", "ghi_wm2": 0.0, "wind_ms": 10.0},
            {"timestamp": ts, "anchor": "helgoland", "ghi_wm2": 0.0, "wind_ms": 12.0},
        ]
    )
    idx = aggregate_location_frame(loc)
    assert idx["wind_onshore_power_proxy_idx"].iloc[0] == pytest.approx(10.0**3)
    assert idx["wind_offshore_power_proxy_idx"].iloc[0] == pytest.approx(12.0**3)
