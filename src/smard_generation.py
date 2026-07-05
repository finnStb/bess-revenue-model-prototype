"""SMARD realisierte Erzeugung (PV, Wind on/offshore) — Pfade und Laden."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_loader import BERLIN

SMARD_GENERATION_REGION = "DE"


@dataclass(frozen=True)
class SmardGenerationSeries:
    key: str
    filter_id: int
    column: str
    label: str


SMARD_ACTUAL_GENERATION: dict[str, SmardGenerationSeries] = {
    "solar": SmardGenerationSeries(
        key="solar",
        filter_id=4068,
        column="actual_solar_mw",
        label="Realisierte Erzeugung Photovoltaik",
    ),
    "wind_onshore": SmardGenerationSeries(
        key="wind_onshore",
        filter_id=4067,
        column="actual_wind_onshore_mw",
        label="Realisierte Erzeugung Wind Onshore",
    ),
    "wind_offshore": SmardGenerationSeries(
        key="wind_offshore",
        filter_id=1225,
        column="actual_wind_offshore_mw",
        label="Realisierte Erzeugung Wind Offshore",
    ),
}


def generation_output_path(data_dir: Path, start: str, end: str) -> Path:
    return data_dir / "raw" / f"smard_actual_generation_{SMARD_GENERATION_REGION}_{start}_{end}.csv"


def resolve_generation_csv_path(data_dir: Path) -> Path:
    raw = data_dir / "raw"
    candidates = sorted(raw.glob(f"smard_actual_generation_{SMARD_GENERATION_REGION}_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"Keine SMARD-Ist-Erzeugung in {raw}. "
            "Zuerst: python scripts/download_smard_actual_generation.py"
        )
    return candidates[-1]


def load_smard_actual_generation(data_dir: Path) -> pd.DataFrame:
    path = resolve_generation_csv_path(data_dir)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(BERLIN)
    return df.set_index("timestamp").sort_index()
