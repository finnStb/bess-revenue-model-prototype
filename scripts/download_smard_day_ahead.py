"""
SMARD-Daten herunterladen: Day-Ahead-Preise + System-Forecasts (DE-LU).

Lädt immer alle Reihen und speichert mit DE-LU-Lieferauflösung:
  - vor Liefertag 01.10.2025: stündlich
  - ab 01.10.2025: 15-min (MTU)

API-Doku: https://github.com/bundesAPI/smard-api

Hinweis zu Filter-IDs: SMARD-UI zeigt oft lange IDs (z. B. 8004169, 1004067),
die chart_data-API nutzt verkürzte IDs (4169, 4067, …).

Beispiel:
  python scripts/download_smard_day_ahead.py
  python scripts/download_smard_day_ahead.py --start 2024-01-01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import apply_de_lu_delivery_resolution_df  # noqa: E402

SMARD_BASE = "https://www.smard.de/app/chart_data"
REGION = "DE-LU"
BERLIN = ZoneInfo("Europe/Berlin")
SMARD_API_RESOLUTION = "quarterhour"
CHUNK_LOOKBACK = timedelta(days=8)

ALL_SERIES_KEYS = (
    "day_ahead_price",
    "forecast_wind_offshore",
    "forecast_wind_onshore",
    "forecast_solar",
    "forecast_load",
    "forecast_residual_load",
)


@dataclass(frozen=True)
class SmardSeries:
    key: str
    filter_id: int
    column: str
    label: str
    unit: str
    ui_filter_id: int


SMARD_SERIES: dict[str, SmardSeries] = {
    "day_ahead_price": SmardSeries(
        key="day_ahead_price",
        filter_id=4169,
        column="price_eur_per_mwh",
        label="Marktpreis Deutschland/Luxemburg (Day-Ahead)",
        unit="EUR/MWh",
        ui_filter_id=8004169,
    ),
    "forecast_wind_offshore": SmardSeries(
        key="forecast_wind_offshore",
        filter_id=1225,
        column="forecast_wind_offshore_mw",
        label="Prognose Wind Offshore (Day-Ahead)",
        unit="MW",
        ui_filter_id=1001225,
    ),
    "forecast_wind_onshore": SmardSeries(
        key="forecast_wind_onshore",
        filter_id=4067,
        column="forecast_wind_onshore_mw",
        label="Prognose Wind Onshore (Day-Ahead)",
        unit="MW",
        ui_filter_id=1004067,
    ),
    "forecast_solar": SmardSeries(
        key="forecast_solar",
        filter_id=4068,
        column="forecast_solar_mw",
        label="Prognose Photovoltaik (Day-Ahead)",
        unit="MW",
        ui_filter_id=1004068,
    ),
    "forecast_load": SmardSeries(
        key="forecast_load",
        filter_id=410,
        column="forecast_load_mw",
        label="Prognose Stromverbrauch (Day-Ahead)",
        unit="MW",
        ui_filter_id=5000410,
    ),
    "forecast_residual_load": SmardSeries(
        key="forecast_residual_load",
        filter_id=4359,
        column="forecast_residual_load_mw",
        label="Prognose Residuallast (Day-Ahead)",
        unit="MW",
        ui_filter_id=5004359,
    ),
}


def _ms_to_berlin(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(BERLIN)


def _berlin_to_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BERLIN)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def _fetch_json(url: str, retries: int = 3, pause_s: float = 1.0) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bess-revenue-model-prototype/0.1"})
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(pause_s * (attempt + 1))
    raise RuntimeError(f"SMARD-Anfrage fehlgeschlagen: {url}") from last_error


def fetch_index_timestamps(filter_id: int, region: str = REGION) -> list[int]:
    url = f"{SMARD_BASE}/{filter_id}/{region}/index_{SMARD_API_RESOLUTION}.json"
    payload = _fetch_json(url)
    return [int(ts) for ts in payload["timestamps"]]


def fetch_chunk(filter_id: int, timestamp_ms: int, region: str = REGION) -> list[list[float]]:
    url = (
        f"{SMARD_BASE}/{filter_id}/{region}/"
        f"{filter_id}_{region}_{SMARD_API_RESOLUTION}_{timestamp_ms}.json"
    )
    payload = _fetch_json(url)
    return payload["series"]


def select_chunk_starts(timestamps_ms: list[int], start: date, end: date) -> list[int]:
    start_ms = _berlin_to_ms(datetime.combine(start, datetime.min.time(), tzinfo=BERLIN))
    end_ms = _berlin_to_ms(datetime.combine(end, datetime.max.time().replace(microsecond=0), tzinfo=BERLIN))

    selected: list[int] = []
    for ts in timestamps_ms:
        if ts + CHUNK_LOOKBACK.total_seconds() * 1000 < start_ms:
            continue
        if ts > end_ms:
            break
        selected.append(ts)
    return selected


def download_smard_series(
    series: SmardSeries,
    start: date,
    end: date,
    pause_s: float = 0.15,
    verbose: bool = True,
    region: str = REGION,
) -> pd.DataFrame:
    index_ts = fetch_index_timestamps(series.filter_id, region=region)
    chunk_starts = select_chunk_starts(index_ts, start, end)

    if verbose:
        print(
            f"SMARD {series.key} | Filter {series.filter_id} | {region} | "
            f"{start} bis {end} | {len(chunk_starts)} Chunks"
        )

    rows: list[tuple[datetime, float]] = []
    for i, ts in enumerate(chunk_starts, start=1):
        chunk = fetch_chunk(series.filter_id, ts, region=region)
        for point in chunk:
            ts_ms, value = int(point[0]), point[1]
            if value is None:
                continue
            rows.append((_ms_to_berlin(ts_ms), float(value)))

        if verbose and (i == 1 or i % 25 == 0 or i == len(chunk_starts)):
            print(f"  Chunk {i}/{len(chunk_starts)} | Start {_ms_to_berlin(ts)} | Punkte bisher {len(rows)}")

        if pause_s > 0 and i < len(chunk_starts):
            time.sleep(pause_s)

    if not rows:
        raise RuntimeError(
            f"Keine Daten für {series.key} (Filter {series.filter_id}) — Zeitraum oder API prüfen."
        )

    df = (
        pd.DataFrame(rows, columns=["timestamp", series.column])
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    start_ts = pd.Timestamp(start, tz=BERLIN)
    end_ts = pd.Timestamp(end, tz=BERLIN) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    df = df.loc[mask].reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(BERLIN)
    return df


def download_all_smard_data(
    start: date,
    end: date,
    pause_s: float = 0.15,
    verbose: bool = True,
) -> pd.DataFrame:
    dfs: list[pd.DataFrame] = []
    for key in ALL_SERIES_KEYS:
        series = SMARD_SERIES[key]
        dfs.append(
            download_smard_series(series, start=start, end=end, pause_s=pause_s, verbose=verbose)
        )

    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="timestamp", how="outer")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    resolved = apply_de_lu_delivery_resolution_df(merged)
    if verbose:
        pre = resolved[resolved["timestamp"] < pd.Timestamp("2025-10-01", tz=BERLIN)]
        post = resolved[resolved["timestamp"] >= pd.Timestamp("2025-10-01", tz=BERLIN)]
        print(
            f"\nDE-LU-Auflösung angewendet: {len(pre):,} stündliche + {len(post):,} 15-min Slots "
            f"= {len(resolved):,} gesamt"
        )
    return resolved


def save_csv(df: pd.DataFrame, output_path: Path, metadata: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export = df.copy()
    export["timestamp"] = export["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    export.to_csv(output_path, index=False)

    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def combined_output_path(root: Path, start: date, end: date) -> Path:
    return root / "data" / "raw" / f"smard_data_{REGION}_{start}_{end}.csv"


def price_output_path(root: Path, start: date, end: date) -> Path:
    return root / "data" / "raw" / f"smard_day_ahead_{REGION}_{start}_{end}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SMARD Day-Ahead-Preise und System-Forecasts (DE-LU) herunterladen"
    )
    parser.add_argument("--start", default="2020-01-01", help="Startdatum YYYY-MM-DD (Berlin)")
    parser.add_argument("--end", default=date.today().isoformat(), help="Enddatum YYYY-MM-DD (Berlin)")
    parser.add_argument("--pause", type=float, default=0.15, help="Pause zwischen API-Calls in Sekunden")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    if end < start:
        raise SystemExit("--end muss >= --start sein")

    verbose = not args.quiet
    combined_df = download_all_smard_data(start=start, end=end, pause_s=args.pause, verbose=verbose)

    combined_path = combined_output_path(ROOT, start, end)
    price_path = price_output_path(ROOT, start, end)

    combined_meta = {
        "source": "SMARD (Bundesnetzagentur)",
        "license": "CC BY 4.0",
        "region": REGION,
        "delivery_resolution": "hourly before 2025-10-01, quarter-hour from 2025-10-01",
        "smard_api_resolution": SMARD_API_RESOLUTION,
        "timezone": "Europe/Berlin",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "rows": len(combined_df),
        "columns": [c for c in combined_df.columns if c != "timestamp"],
        "series": [
            {
                "key": SMARD_SERIES[k].key,
                "filter_id": SMARD_SERIES[k].filter_id,
                "ui_filter_id": SMARD_SERIES[k].ui_filter_id,
                "column": SMARD_SERIES[k].column,
                "unit": SMARD_SERIES[k].unit,
            }
            for k in ALL_SERIES_KEYS
        ],
        "forecast_timing_note": (
            "SMARD Day-Ahead-Forecasts werden typ. um 18:00 D-1 veröffentlicht — "
            "nicht strikt kausal für DA-Gate-Closure ~12:00; als Proxy-Features dokumentieren."
        ),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_docs": "https://github.com/bundesAPI/smard-api",
    }
    save_csv(combined_df, combined_path, combined_meta)

    price_df = combined_df[["timestamp", "price_eur_per_mwh"]].copy()
    price_meta = {
        **combined_meta,
        "series_key": "day_ahead_price",
        "filter_id": SMARD_SERIES["day_ahead_price"].filter_id,
        "filter_label": SMARD_SERIES["day_ahead_price"].label,
        "unit": "EUR/MWh",
        "derived_from": combined_path.name,
    }
    save_csv(price_df, price_path, price_meta)

    if verbose:
        print(f"\nGespeichert: {combined_path}")
        print(f"Preise:     {price_path}")
        print(f"Zeilen: {len(combined_df):,}")
        print(f"Zeitraum: {combined_df['timestamp'].min()} -> {combined_df['timestamp'].max()}")
        col = "price_eur_per_mwh"
        print(
            f"Preis EUR/MWh: min={combined_df[col].min():.2f} "
            f"max={combined_df[col].max():.2f} "
            f"mean={combined_df[col].mean():.2f}"
        )
        neg = (combined_df[col] < 0).sum()
        print(f"Negative Preise: {neg:,} ({100 * neg / len(combined_df):.1f}%)")


if __name__ == "__main__":
    main()
