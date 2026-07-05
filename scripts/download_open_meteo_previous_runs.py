"""
Open-Meteo Previous Runs (previous_day2) für DE-Wetterindizes herunterladen.

Variablen:
  - shortwave_radiation_previous_day2  (GHI-Proxy für PV)
  - wind_speed_100m_previous_day2      (m/s, Proxy für Wind-Leistung)

10 Ankerpunkte → Parquet (long) + aggregierter DE-Index.

Archiv: die meisten Modelle ab Jan 2024; für konsistente Abdeckung Default ab 2024-03-01.

Beispiel:
  python scripts/download_open_meteo_previous_runs.py
  python scripts/download_open_meteo_previous_runs.py --start 2024-06-01 --end 2024-06-30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import BERLIN  # noqa: E402
from open_meteo_de_weather_index import (  # noqa: E402
    DE_WEATHER_ANCHORS,
    DEFAULT_START_DATE,
    HOURLY_GHI,
    HOURLY_WIND_100M,
    OPEN_METEO_PREVIOUS_RUNS_BASE,
    aggregate_location_frame,
    index_parquet_path,
    locations_parquet_path,
)

CHUNK_DAYS = 31
PAUSE_S = 0.35


def _require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Parquet speichern benötigt pyarrow. "
            "Installieren: pip install -r requirements.txt  (oder: pip install pyarrow>=14.0)"
        ) from exc


def _fetch_previous_runs_batch(
    anchors: tuple,
    start: date,
    end: date,
    retries: int = 3,
) -> list[dict]:
    lat = ",".join(str(a.lat) for a in anchors)
    lon = ",".join(str(a.lon) for a in anchors)
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": f"{HOURLY_GHI},{HOURLY_WIND_100M}",
        "wind_speed_unit": "ms",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
    }
    url = f"{OPEN_METEO_PREVIOUS_RUNS_BASE}?{urllib.parse.urlencode(params)}"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bess-revenue-model-prototype/0.1"})
            with urllib.request.urlopen(req, timeout=120) as response:
                payload = json.loads(response.read())
            if isinstance(payload, list):
                return payload
            return [payload]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(PAUSE_S * (attempt + 2))
    raise RuntimeError(f"Open-Meteo-Anfrage fehlgeschlagen ({start}–{end}): {url}") from last_error


def _parse_location_response(anchor_name: str, payload: dict) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    ghi = hourly.get(HOURLY_GHI) or []
    wind = hourly.get(HOURLY_WIND_100M) or []
    if not times:
        return pd.DataFrame(columns=["timestamp", "anchor", "ghi_wm2", "wind_ms"])

    # UTC von der API → Europe/Berlin (vermeidet DST-Fall-back-Probleme bei tz_localize)
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True).tz_convert(BERLIN),
            "anchor": anchor_name,
            "ghi_wm2": pd.to_numeric(ghi, errors="coerce"),
            "wind_ms": pd.to_numeric(wind, errors="coerce"),
        }
    )
    return df


def download_locations(
    start: date,
    end: date,
    verbose: bool = True,
) -> pd.DataFrame:
    anchors = DE_WEATHER_ANCHORS
    parts: list[pd.DataFrame] = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS - 1), end)
        if verbose:
            print(f"Open-Meteo previous_day2 | {chunk_start} – {chunk_end} | {len(anchors)} Orte")

        responses = _fetch_previous_runs_batch(anchors, chunk_start, chunk_end)
        if len(responses) != len(anchors):
            raise RuntimeError(
                f"Erwartet {len(anchors)} Antworten, erhalten {len(responses)} "
                f"({chunk_start}–{chunk_end})"
            )

        for anchor, payload in zip(anchors, responses):
            parts.append(_parse_location_response(anchor.name, payload))

        chunk_start = chunk_end + timedelta(days=1)
        if chunk_start <= end and PAUSE_S > 0:
            time.sleep(PAUSE_S)

    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["timestamp", "anchor"], keep="last").sort_values(
        ["timestamp", "anchor"]
    )
    return out.reset_index(drop=True)


def save_outputs(locations: pd.DataFrame, data_dir: Path, start: date, end: date, verbose: bool) -> None:
    loc_path = locations_parquet_path(data_dir)
    idx_path = index_parquet_path(data_dir)
    loc_path.parent.mkdir(parents=True, exist_ok=True)

    locations.to_parquet(loc_path, index=False)
    index_df = aggregate_location_frame(locations)
    index_df.to_parquet(idx_path, index=False)

    meta = {
        "source": "Open-Meteo Previous Runs API",
        "endpoint": OPEN_METEO_PREVIOUS_RUNS_BASE,
        "lead_time": "previous_day2",
        "variables": [HOURLY_GHI, HOURLY_WIND_100M],
        "anchors": [
            {
                "name": a.name,
                "lat": a.lat,
                "lon": a.lon,
                "pv_weight": a.pv_weight,
                "wind_onshore_weight": a.wind_onshore_weight,
                "wind_offshore_weight": a.wind_offshore_weight,
            }
            for a in DE_WEATHER_ANCHORS
        ],
        "start": start.isoformat(),
        "end": end.isoformat(),
        "location_rows": len(locations),
        "index_rows": len(index_df),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "docs": "https://open-meteo.com/en/docs/previous-runs-api",
    }
    loc_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if verbose:
        print(f"\nGespeichert: {loc_path} ({len(locations):,} Zeilen)")
        print(f"Index:      {idx_path} ({len(index_df):,} Stunden)")
        print(f"Zeitraum:   {index_df['timestamp'].min()} -> {index_df['timestamp'].max()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open-Meteo previous_day2 Wetterindizes (DE)")
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE.isoformat(),
        help=f"Startdatum YYYY-MM-DD (Default: {DEFAULT_START_DATE})",
    )
    parser.add_argument("--end", default=date.today().isoformat(), help="Enddatum YYYY-MM-DD")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    _require_parquet_engine()
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if end < start:
        raise SystemExit("--end muss >= --start sein")

    locations = download_locations(start, end, verbose=not args.quiet)
    save_outputs(locations, ROOT / "data", start, end, verbose=not args.quiet)


if __name__ == "__main__":
    main()
