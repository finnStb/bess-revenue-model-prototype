"""Tests für GitHub Pages Report-Generierung."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from report_pages import (  # noqa: E402
    load_metrics,
    make_oracle_share_chart,
    make_revenue_bar_chart,
    render_index_html,
)


@pytest.fixture
def sample_metrics() -> dict:
    path = Path(__file__).resolve().parents[1] / "docs" / "data" / "report_metrics.json"
    if not path.is_file():
        pytest.skip("report_metrics.json fehlt — export_report_metrics.py ausführen")
    return load_metrics(path)


def test_revenue_chart_from_metrics(sample_metrics):
    fig = make_revenue_bar_chart(sample_metrics)
    assert len(fig.data) == 1
    assert len(fig.data[0].y) == 4


def test_render_html_contains_sections(sample_metrics):
    fragments = {
        "revenue_bar": "<div id='chart-revenue'></div>",
        "daily_quantiles": "<div id='chart-daily-quantiles'></div>",
        "monthly_revenue": "",
        "strategy_explorer": "",
    }
    html_out = render_index_html(sample_metrics, fragments, repo_url="https://github.com/example/repo")
    assert "Lern-Experiment" in html_out
    assert "Lernprojekt" in html_out
    assert "plotly-2.35.2.min.js" in html_out
    assert "id=\"ergebnisse\"" in html_out
    assert "chart-revenue" in html_out
    assert "chart-daily-quantiles" in html_out
    assert "Telis" in html_out
    assert "SMARD.de (CC BY 4.0)" in html_out
    assert "nicht-kommerzieller Prototyp" in html_out
    assert "metrics-table" not in html_out


def test_oracle_share_chart(sample_metrics):
    fig = make_oracle_share_chart(sample_metrics)
    assert fig.data[0].orientation == "h"
