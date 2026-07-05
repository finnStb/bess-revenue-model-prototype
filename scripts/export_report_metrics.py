#!/usr/bin/env python3
"""
Strategie-Vergleich exportieren: Oracle, Naive, Ridge-OM, HistGBM-OM → JSON.

Voraussetzungen:
  python scripts/download_smard_day_ahead.py
  python scripts/download_open_meteo_previous_runs.py

Beispiel:
  python scripts/export_report_metrics.py
  python scripts/export_report_metrics.py --start 2025-08-01 --end 2025-09-30
  python scripts/export_report_metrics.py --output docs/data/report_metrics.json --fast
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from report_metrics import (  # noqa: E402
    DEFAULT_DISPATCH_END,
    DEFAULT_DISPATCH_START,
    DEFAULT_FIRST_TEST_MONTH,
    DEFAULT_LAST_TEST_MONTH,
    ReportWindow,
    export_report_metrics,
)


def _month_label(ts: str) -> str:
    """YYYY-MM-DD → YYYY-MM für first/last test month."""
    return ts[:7]


def main() -> int:
    parser = argparse.ArgumentParser(description="BESS-Strategievergleich als JSON exportieren.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Datenverzeichnis (SMARD + Open-Meteo)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=ROOT / "docs" / "data" / "report_metrics.json",
        help="Ziel-JSON (Standard: docs/data/report_metrics.json)",
    )
    parser.add_argument("--start", default=DEFAULT_DISPATCH_START, help="Dispatch-Start (YYYY-MM-DD)")
    parser.add_argument("--end", default=DEFAULT_DISPATCH_END, help="Dispatch-Ende (YYYY-MM-DD)")
    parser.add_argument(
        "--first-test-month",
        default=None,
        help="Erster ML-Testmonat YYYY-MM (Standard: Monat von --start)",
    )
    parser.add_argument(
        "--last-test-month",
        default=None,
        help="Letzter ML-Testmonat YYYY-MM (Standard: Monat von --end)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="HistGBM mit max_iter=80 (schneller, leicht abweichende Werte)",
    )
    parser.add_argument("--quiet", action="store_true", help="Weniger Konsolen-Ausgabe")
    args = parser.parse_args()

    window = ReportWindow(
        dispatch_start=args.start,
        dispatch_end=args.end,
        first_test_month=args.first_test_month or _month_label(args.start),
        last_test_month=args.last_test_month or _month_label(args.end),
    )
    histgbm_max_iter = 80 if args.fast else 400

    try:
        out = export_report_metrics(
            args.data_dir,
            args.output,
            window=window,
            histgbm_max_iter=histgbm_max_iter,
            verbose=not args.quiet,
        )
    except FileNotFoundError as exc:
        print(f"FEHLER: {exc}", file=sys.stderr)
        print("Bitte SMARD- und Open-Meteo-Daten laden (siehe Skript-Docstring).", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"FEHLER: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"\nFertig -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
