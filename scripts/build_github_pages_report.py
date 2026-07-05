#!/usr/bin/env python3
"""
GitHub Pages Report aus report_metrics.json bauen.

Erzeugt docs/index.html mit eingebetteten Plotly-Charts (CDN, interaktiv).

Voraussetzung:
  python scripts/export_report_metrics.py
  # optional: Daten für Live-Charts (Forecast-Woche, Dispatch-Tag)

Beispiel:
  python scripts/build_github_pages_report.py
  python scripts/build_github_pages_report.py --repo-url https://github.com/you/bess-revenue-model-prototype
  python scripts/build_github_pages_report.py --metrics-only   # nur Charts aus JSON, ohne Daten-Recompute
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from report_pages import build_github_pages  # noqa: E402

DEFAULT_METRICS = ROOT / "docs" / "data" / "report_metrics.json"
DEFAULT_DOCS = ROOT / "docs"
DEFAULT_DATA = ROOT / "data"
CSS_SRC = ROOT / "docs" / "css" / "style.css"


def main() -> int:
    parser = argparse.ArgumentParser(description="GitHub Pages HTML-Report generieren.")
    parser.add_argument(
        "--metrics",
        type=Path,
        default=DEFAULT_METRICS,
        help="Pfad zu report_metrics.json",
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS, help="docs/ Ausgabeverzeichnis")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="Daten für Live-Charts")
    parser.add_argument("--repo-url", default="", help="GitHub Repository URL für Buttons/Links")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Keine Live-Charts (Forecast-Woche, Dispatch-Tag) — nur JSON-basierte Plots",
    )
    args = parser.parse_args()

    if not args.metrics.is_file():
        print(f"FEHLER: Metriken nicht gefunden: {args.metrics}", file=sys.stderr)
        print("Zuerst: python scripts/export_report_metrics.py", file=sys.stderr)
        return 1

    repo_url = args.repo_url.strip() or None

    try:
        index_path = build_github_pages(
            args.metrics,
            args.docs_dir,
            args.data_dir,
            repo_url=repo_url,
            include_live_charts=not args.metrics_only,
        )
    except FileNotFoundError as exc:
        print(f"FEHLER: {exc}", file=sys.stderr)
        return 1

    # CSS sicherstellen (liegt im Repo, nicht überschreiben wenn identisch)
    if CSS_SRC.is_file():
        dest_css = args.docs_dir / "css" / "style.css"
        if not dest_css.exists() or dest_css.read_bytes() != CSS_SRC.read_bytes():
            shutil.copy2(CSS_SRC, dest_css)

    print(f"Fertig -> {index_path}")
    print("GitHub Pages: Repository Settings -> Pages -> Deploy from branch -> /docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
