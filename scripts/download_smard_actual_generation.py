"""
SMARD realisierte PV- und Wind-Erzeugung (MW, Region DE) herunterladen.

Filter-IDs (Ist-Erzeugung, nicht Day-Ahead-Prognose):
  - 4068 Photovoltaik
  - 4067 Wind Onshore
  - 1225 Wind Offshore

Beispiel:
  python scripts/download_smard_actual_generation.py --start 2024-03-01
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data_loader import apply_de_lu_delivery_resolution_df  # noqa: E402
from download_smard_day_ahead import SmardSeries, download_smard_series, save_csv  # noqa: E402
from smard_generation import (  # noqa: E402
    SMARD_ACTUAL_GENERATION,
    SMARD_GENERATION_REGION,
    generation_output_path,
)


def download_all(start: date, end: date, pause_s: float, verbose: bool) -> "pd.DataFrame":
    import pandas as pd

    dfs = []
    for spec in SMARD_ACTUAL_GENERATION.values():
        series = SmardSeries(
            key=spec.key,
            filter_id=spec.filter_id,
            column=spec.column,
            label=spec.label,
            unit="MW",
            ui_filter_id=spec.filter_id,
        )
        dfs.append(
            download_smard_series(
                series,
                start=start,
                end=end,
                pause_s=pause_s,
                verbose=verbose,
                region=SMARD_GENERATION_REGION,
            )
        )
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="timestamp", how="outer")
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    return apply_de_lu_delivery_resolution_df(merged)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SMARD Ist-Erzeugung PV/Wind (DE)")
    parser.add_argument("--start", default="2024-03-01", help="Startdatum YYYY-MM-DD")
    parser.add_argument("--end", default=date.today().isoformat(), help="Enddatum YYYY-MM-DD")
    parser.add_argument("--pause", type=float, default=0.15)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if end < start:
        raise SystemExit("--end muss >= --start sein")

    verbose = not args.quiet
    df = download_all(start, end, pause_s=args.pause, verbose=verbose)
    out = generation_output_path(ROOT / "data", start.isoformat(), end.isoformat())
    meta = {
        "source": "SMARD (Bundesnetzagentur)",
        "license": "CC BY 4.0",
        "region": SMARD_GENERATION_REGION,
        "data_type": "actual_generation_mw",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "rows": len(df),
        "series": [
            {"key": s.key, "filter_id": s.filter_id, "column": s.column}
            for s in SMARD_ACTUAL_GENERATION.values()
        ],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_csv(df, out, meta)
    if verbose:
        print(f"\nGespeichert: {out} ({len(df):,} Zeilen)")
        print(f"Zeitraum: {df['timestamp'].min()} -> {df['timestamp'].max()}")


if __name__ == "__main__":
    main()
