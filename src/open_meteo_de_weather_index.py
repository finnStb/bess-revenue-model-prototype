"""
Kapazitäts-gewichtete Open-Meteo Previous-Runs-Wetterindizes für Deutschland.

Modus: ``previous_day2`` — Vorhersage 48 h vor Valid Time (konservativ kausal für D-1 12:00 DA).

Zehn Ankerpunkte:
- 5 PV (Süd/Ost)
- 3 Wind **Onshore** (Nord: Husum, Emden, Rostock)
- 2 Wind **Offshore**-Proxy (Nordsee: Helgoland, Cuxhaven)

Wind-Leistung je Standort ~ v³; national gilt ``Σ wᵢ·vᵢ³`` (pro Anker kubieren, dann gewichten),
nicht ``(Σ wᵢ·vᵢ)³``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from data_loader import BERLIN

OPEN_METEO_PREVIOUS_RUNS_BASE = "https://previous-runs-api.open-meteo.com/v1/forecast"
DEFAULT_START_DATE = date(2024, 3, 1)
LEAD_TIME_SUFFIX = "previous_day2"
HOURLY_GHI = f"shortwave_radiation_{LEAD_TIME_SUFFIX}"
HOURLY_WIND_100M = f"wind_speed_100m_{LEAD_TIME_SUFFIX}"

INDEX_COLUMNS = [
    "timestamp",
    "pv_ghi_idx",
    "wind_speed_idx",
    "wind_power_proxy_idx",
    "wind_onshore_speed_idx",
    "wind_onshore_power_proxy_idx",
    "wind_offshore_speed_idx",
    "wind_offshore_power_proxy_idx",
]


@dataclass(frozen=True)
class WeatherAnchor:
    name: str
    lat: float
    lon: float
    pv_weight: float = 0.0
    wind_onshore_weight: float = 0.0
    wind_offshore_weight: float = 0.0


DE_WEATHER_ANCHORS: tuple[WeatherAnchor, ...] = (
    WeatherAnchor("freiburg", 47.99, 7.85, pv_weight=0.22),
    WeatherAnchor("muenchen", 48.14, 11.58, pv_weight=0.24),
    WeatherAnchor("stuttgart", 48.78, 9.18, pv_weight=0.22),
    WeatherAnchor("koeln", 50.94, 6.96, pv_weight=0.14),
    WeatherAnchor("berlin", 52.52, 13.41, pv_weight=0.18),
    WeatherAnchor("husum", 54.48, 9.05, wind_onshore_weight=0.34),
    WeatherAnchor("emden", 53.37, 7.21, wind_onshore_weight=0.33),
    WeatherAnchor("rostock", 54.09, 12.13, wind_onshore_weight=0.33),
    WeatherAnchor("helgoland", 54.19, 7.89, wind_offshore_weight=0.55),
    WeatherAnchor("cuxhaven", 53.87, 8.70, wind_offshore_weight=0.45),
)


def locations_parquet_path(data_dir: Path) -> Path:
    return data_dir / "raw" / "open_meteo_previous_day2_locations.parquet"


def index_parquet_path(data_dir: Path) -> Path:
    return data_dir / "raw" / "open_meteo_previous_day2_de_index.parquet"


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in weights.items()}


def _anchor_weights(attr: str) -> dict[str, float]:
    raw = {a.name: getattr(a, attr) for a in DE_WEATHER_ANCHORS if getattr(a, attr) > 0}
    return _normalize_weights(raw)


def _weighted_wind_index(
    wide: pd.DataFrame,
    weights: dict[str, float],
    transform: Callable[[pd.Series], pd.Series],
) -> pd.Series:
    available = {n: w for n, w in weights.items() if f"wind_ms_{n}" in wide.columns}
    available = _normalize_weights(available)
    out = pd.Series(0.0, index=wide.index)
    for name, w in available.items():
        col = f"wind_ms_{name}"
        out = out + transform(wide[col].fillna(0.0)) * w
    return out


def aggregate_location_frame(locations: pd.DataFrame) -> pd.DataFrame:
    """Rohdaten (long) → nationale Indizes inkl. getrennter Onshore/Offshore-Wind-Proxies."""
    required = {"timestamp", "anchor", "ghi_wm2", "wind_ms"}
    missing = required - set(locations.columns)
    if missing:
        raise ValueError(f"locations-Frame fehlt Spalten: {sorted(missing)}")

    pv_w = _anchor_weights("pv_weight")
    onshore_w = _anchor_weights("wind_onshore_weight")
    offshore_w = _anchor_weights("wind_offshore_weight")
    all_wind_w = _normalize_weights({**{k: v for k, v in onshore_w.items()}, **{k: v for k, v in offshore_w.items()}})

    wide = locations.pivot_table(
        index="timestamp", columns="anchor", values=["ghi_wm2", "wind_ms"], aggfunc="first"
    )
    wide.columns = [f"{var}_{anchor}" for var, anchor in wide.columns]
    wide = wide.sort_index()

    pv_ghi = pd.Series(0.0, index=wide.index)
    pv_available = _normalize_weights({n: w for n, w in pv_w.items() if f"ghi_wm2_{n}" in wide.columns})
    for name, w in pv_available.items():
        col = f"ghi_wm2_{name}"
        pv_ghi = pv_ghi + wide[col].fillna(0.0) * w

    linear = lambda s: s
    cubed = lambda s: s**3

    wind_onshore_speed = _weighted_wind_index(wide, onshore_w, linear)
    wind_onshore_power = _weighted_wind_index(wide, onshore_w, cubed)
    wind_offshore_speed = _weighted_wind_index(wide, offshore_w, linear)
    wind_offshore_power = _weighted_wind_index(wide, offshore_w, cubed)

    out = pd.DataFrame(
        {
            "pv_ghi_idx": pv_ghi,
            "wind_speed_idx": _weighted_wind_index(wide, all_wind_w, linear),
            "wind_power_proxy_idx": _weighted_wind_index(wide, all_wind_w, cubed),
            "wind_onshore_speed_idx": wind_onshore_speed,
            "wind_onshore_power_proxy_idx": wind_onshore_power,
            "wind_offshore_speed_idx": wind_offshore_speed,
            "wind_offshore_power_proxy_idx": wind_offshore_power,
        },
        index=wide.index,
    )
    out.index.name = "timestamp"
    return out.reset_index()


def rebuild_de_index_parquet(data_dir: Path) -> pd.DataFrame:
    """Index aus vorhandener locations-Parquet neu berechnen (ohne API-Redownload)."""
    locations = load_locations_frame(data_dir)
    index_df = aggregate_location_frame(locations)
    path = index_parquet_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_parquet(path, index=False)
    return index_df


def load_locations_frame(data_dir: Path) -> pd.DataFrame:
    path = locations_parquet_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Open-Meteo-Rohdaten fehlen: {path}\n"
            "Zuerst: python scripts/download_open_meteo_previous_runs.py"
        )
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(BERLIN)
    return df.sort_values(["timestamp", "anchor"]).reset_index(drop=True)


def load_de_weather_index(data_dir: Path) -> pd.DataFrame:
    path = index_parquet_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Open-Meteo-Index fehlt: {path}\n"
            "Zuerst: python scripts/download_open_meteo_previous_runs.py"
        )
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(BERLIN)
    return df.set_index("timestamp").sort_index()
