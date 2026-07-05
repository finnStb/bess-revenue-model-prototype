"""
GitHub Pages Report: Plotly-Fragmente und HTML aus report_metrics.json.
"""

from __future__ import annotations

import html
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from economics import EconomicsResult
from forecast_evaluation import (
    arbitrage_pair_stats,
    fifo_import_export_pairs,
    make_arbitrage_joint_figure,
    make_spread_distribution_figure_fixed_bins,
)
from plots import create_dispatch_plot
from report_dispatch import (
    StrategyDispatchBundle,
    daily_net_revenue_quantiles,
    run_all_strategy_bundles,
)

from report_metrics import STRATEGY_ORDER

PLOTLY_FONT = dict(family="Inter, system-ui, sans-serif")

STRATEGY_COLORS = {
    "oracle": "#7c3aed",
    "histgbm_open_meteo": "#0d9488",
    "ridge_open_meteo": "#ea580c",
    "naive": "#64748b",
}

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"

KATEX_HEAD = """
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script>
    document.addEventListener("DOMContentLoaded", function () {
      if (window.renderMathInElement) {
        renderMathInElement(document.body, { throwOnError: false });
      }
    });
  </script>
"""

STRATEGY_TAB_JS = """
<script>
document.querySelectorAll(".strategy-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const sid = btn.dataset.strategy;
    document.querySelectorAll(".strategy-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".strategy-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const panel = document.querySelector('.strategy-panel[data-strategy="' + sid + '"]');
    if (panel) panel.classList.add("active");
    window.dispatchEvent(new Event("resize"));
  });
});
</script>
"""

FORECAST_WEEK_START = "2025-09-01"  # legacy / optional
FORECAST_WEEK_END = "2025-09-07"


def load_metrics(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def fig_to_fragment(fig: go.Figure, div_id: str) -> str:
    return pio.to_html(fig, full_html=False, include_plotlyjs=False, div_id=div_id)


def _fmt_int(value: float | int) -> str:
    return f"{int(round(float(value))):,}".replace(",", ".")


def _fmt_pct(value: float) -> str:
    return f"{value:.1f} %".replace(".", ",")


def make_revenue_bar_chart(metrics: dict[str, Any]) -> go.Figure:
    strategies = metrics["strategies"]
    order = [s for s in STRATEGY_ORDER if s in strategies]
    labels = [strategies[s]["label_short_de"] for s in order]
    values = [strategies[s]["economics"]["revenue_per_mw_per_year_eur"] for s in order]
    colors = [STRATEGY_COLORS[s] for s in order]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[_fmt_int(v) for v in values],
            textposition="outside",
            textfont=dict(size=13, color="#334155"),
            hovertemplate="%{x}<br>%{y:,.0f} EUR/MW/a<extra></extra>",
        )
    )
    fig.update_layout(
        title="",
        template="plotly_white",
        height=380,
        margin=dict(t=30, b=50, l=50, r=20),
        yaxis_title="EUR/MW/a (hochgerechnet)",
        showlegend=False,
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    fig.update_yaxes(tickformat=",.0f", gridcolor="#e2e8f0")
    return fig


def make_oracle_share_chart(metrics: dict[str, Any]) -> go.Figure:
    comparison = metrics["comparison"]
    share = comparison["share_of_oracle_pct"]
    order = [s for s in ("naive", "ridge_open_meteo", "histgbm_open_meteo") if s in share]
    labels = [metrics["strategies"][s]["label_short_de"] for s in order]
    values = [share[s] for s in order]
    colors = [STRATEGY_COLORS[s] for s in order]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[_fmt_pct(v) for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.1f} % von Oracle<extra></extra>",
        )
    )
    fig.add_vline(x=100, line_dash="dot", line_color="#7c3aed", annotation_text="Oracle", annotation_position="top")
    fig.update_layout(
        template="plotly_white",
        height=280,
        margin=dict(t=20, b=40, l=10, r=60),
        xaxis_title="Anteil am Oracle-Erlös",
        xaxis=dict(range=[0, 105], ticksuffix=" %"),
        showlegend=False,
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    return fig


def make_monthly_revenue_chart(metrics: dict[str, Any]) -> go.Figure:
    strategies = metrics["strategies"]
    causal_ids = [s for s in STRATEGY_ORDER if s in strategies and s != "oracle"]
    months = sorted(
        {
            m
            for sid in causal_ids
            for m in strategies[sid].get("monthly_net_revenue_eur", {})
        }
    )
    fig = go.Figure()
    for sid in causal_ids + (["oracle"] if "oracle" in strategies else []):
        monthly = strategies[sid].get("monthly_net_revenue_eur", {})
        fig.add_trace(
            go.Bar(
                name=strategies[sid]["label_short_de"],
                x=months,
                y=[monthly.get(m, 0) for m in months],
                marker_color=STRATEGY_COLORS[sid],
            )
        )
    fig.update_layout(
        barmode="group",
        template="plotly_white",
        height=360,
        margin=dict(t=20, b=50, l=50, r=20),
        yaxis_title="Nettoerlös EUR",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    fig.update_yaxes(tickformat=",.0f", gridcolor="#e2e8f0")
    return fig


def make_forecast_mae_chart(metrics: dict[str, Any]) -> go.Figure:
    labels: list[str] = []
    maes: list[float] = []
    colors: list[str] = []

    naive_fm = metrics["strategies"]["naive"].get("forecast_metrics")
    if naive_fm and "mae_eur_per_mwh" in naive_fm:
        labels.append("Naive")
        maes.append(naive_fm["mae_eur_per_mwh"])
        colors.append(STRATEGY_COLORS["naive"])

    for sid in ("ridge_open_meteo", "histgbm_open_meteo"):
        fm = metrics["strategies"][sid].get("forecast_metrics", {})
        dispatch_fm = fm.get("dispatch_window", fm)
        if dispatch_fm and "mae_eur_per_mwh" in dispatch_fm:
            labels.append(metrics["strategies"][sid]["label_short_de"])
            maes.append(dispatch_fm["mae_eur_per_mwh"])
            colors.append(STRATEGY_COLORS[sid])

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=maes,
            marker_color=colors,
            text=[f"{m:.1f}" for m in maes],
            textposition="outside",
            hovertemplate="%{x}<br>MAE %{y:.2f} EUR/MWh<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(t=20, b=50, l=50, r=20),
        yaxis_title="MAE EUR/MWh",
        showlegend=False,
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    return fig


STRATEGY_CSS = {
    "oracle": "oracle",
    "histgbm_open_meteo": "histgbm",
    "ridge_open_meteo": "ridge",
    "naive": "naive",
}


def _apply_plot_style(fig: go.Figure, *, height: int | None = None) -> go.Figure:
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        font=PLOTLY_FONT,
        title="",
        margin=dict(t=24, b=48, l=56, r=24),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    return fig


def _dedupe_cashflow(cashflow: pd.DataFrame) -> pd.DataFrame:
    return cashflow[~cashflow.index.duplicated(keep="last")].sort_index()


def make_styled_dispatch_figure(bundle: StrategyDispatchBundle) -> go.Figure:
    """Voller Backtest-Zeitraum: Preis, SoC, Dispatch, kumulierter Nettoerlös."""
    cf = _dedupe_cashflow(bundle.economics.cashflow)
    economics = replace(bundle.economics, cashflow=cf)
    forecast = None
    if bundle.forecast_used is not None:
        forecast = bundle.forecast_used[~bundle.forecast_used.index.duplicated(keep="last")]
    fig = create_dispatch_plot(
        bundle.dispatch_result,
        economics,
        forecast_prices=forecast,
    )
    return _apply_plot_style(fig, height=780)


_ARBITRAGE_COLORBAR = dict(
    title="MWh",
    len=0.4,
    thickness=15,
    x=1.05,
    y=1.15,
    xref="paper",
    yref="paper",
    xanchor="right",
    yanchor="top",
    orientation="v",
)


def _make_arbitrage_figure(bundle: StrategyDispatchBundle) -> go.Figure:
    cf = _dedupe_cashflow(bundle.economics.cashflow)
    dt_series = pd.Series(1.0, index=cf.index)
    pairs = fifo_import_export_pairs(cf, dt_series)
    stats = arbitrage_pair_stats(
        pairs,
        bundle.config.costs.trading_fee_eur_per_mwh,
        bundle.config.costs.degradation_cost_eur_per_mwh_throughput,
    )
    fig = make_arbitrage_joint_figure(
        pairs,
        stats,
        title="",
        colorbar=_ARBITRAGE_COLORBAR,
    )
    fig = _apply_plot_style(fig, height=560)
    fig.update_layout(margin=dict(t=24, b=48, l=56, r=16))
    return fig


def _make_spread_figure(bundle: StrategyDispatchBundle) -> go.Figure:
    cf = _dedupe_cashflow(bundle.economics.cashflow)
    dt_series = pd.Series(1.0, index=cf.index)
    pairs = fifo_import_export_pairs(cf, dt_series)
    stats = arbitrage_pair_stats(
        pairs,
        bundle.config.costs.trading_fee_eur_per_mwh,
        bundle.config.costs.degradation_cost_eur_per_mwh_throughput,
    )
    fig = make_spread_distribution_figure_fixed_bins(
        pairs,
        stats.round_trip_cost,
        bin_width=20.0,
        title="",
    )
    return _apply_plot_style(fig, height=340)


def make_daily_revenue_quantile_figure(
    bundles: dict[str, StrategyDispatchBundle],
) -> go.Figure:
    """Täglicher Nettoerlös: Q10–Q90 aller Strategien auf einer Achse."""
    fig = go.Figure()
    bottom_to_top = list(reversed(STRATEGY_ORDER))
    y_labels: list[str] = []

    for sid in bottom_to_top:
        if sid not in bundles:
            continue
        bundle = bundles[sid]
        q = daily_net_revenue_quantiles(bundle.economics.cashflow)
        if q.get("n_days", 0) == 0:
            continue
        label = bundle.label_short
        y_labels.append(label)
        color = STRATEGY_COLORS[sid]

        fig.add_trace(
            go.Scatter(
                x=[q["q10"], q["q90"]],
                y=[label, label],
                mode="lines",
                line=dict(color=color, width=8),
                opacity=0.35,
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[q["q25"], q["q75"]],
                y=[label, label],
                mode="lines",
                line=dict(color=color, width=18),
                showlegend=False,
                hovertemplate=(
                    f"{label}<br>Q25: {_fmt_int(q['q25'])} EUR<br>"
                    f"Q75: {_fmt_int(q['q75'])} EUR<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[q["q50"]],
                y=[label],
                mode="markers",
                marker=dict(
                    color=color,
                    size=13,
                    symbol="diamond",
                    line=dict(color="white", width=1.5),
                ),
                showlegend=False,
                hovertemplate=f"Median: %{{x:,.0f}} EUR<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        height=max(300, 72 * len(y_labels)),
        margin=dict(l=120, r=32, t=24, b=48),
        xaxis_title="Täglicher Nettoerlös (EUR)",
        yaxis=dict(categoryorder="array", categoryarray=y_labels),
        font=PLOTLY_FONT,
        showlegend=False,
    )
    fig.update_xaxes(tickformat=",.0f", gridcolor="#e2e8f0")
    return fig


def build_strategy_explorer_section(
    bundles: dict[str, StrategyDispatchBundle],
) -> str:
    tab_buttons: list[str] = []
    panels: list[str] = []

    for i, sid in enumerate(STRATEGY_ORDER):
        bundle = bundles[sid]
        active = " active" if i == 0 else ""
        tab_buttons.append(
            f'<button type="button" class="strategy-tab{active}" data-strategy="{sid}">'
            f"{html.escape(bundle.label_short)}</button>"
        )

        fig_dispatch = make_styled_dispatch_figure(bundle)
        fig_arb = _make_arbitrage_figure(bundle)
        fig_spread = _make_spread_figure(bundle)

        panels.append(
            f'<div class="strategy-panel{active}" data-strategy="{sid}">'
            f'<div class="chart-wrap">'
            f"<h3>Dispatch über den gesamten Backtest-Zeitraum</h3>"
            f'{fig_to_fragment(fig_dispatch, f"chart-dispatch-{sid}")}'
            f'<p class="chart-caption">Optimierung auf Prognose (gestrichelt, falls vorhanden), '
            f"Abrechnung mit realisierten SMARD-Preisen. Unten: kumulierter Nettoerlös.</p>"
            f"</div>"
            f'<div class="split" style="margin-top:1rem;">'
            f'<div class="chart-wrap">'
            f"<h3>Einkaufs- vs. Verkaufspreis (FIFO-gepaart)</h3>"
            f'{fig_to_fragment(fig_arb, f"chart-arb-{sid}")}'
            f'<p class="chart-caption">Jede geladene MWh wird der später verkauften zugeordnet. '
            f"Punkte über der Diagonale = mit Gewinn verkauft.</p>"
            f"</div>"
            f'<div class="chart-wrap">'
            f"<h3>Verteilung Netto-Spread je MWh</h3>"
            f'{fig_to_fragment(fig_spread, f"chart-spread-{sid}")}'
            f'<p class="chart-caption">Spread nach Handels- und Degradationskosten, 20-EUR-Bins ab 0. '
            f"Alles rechts der 0 hat sich gelohnt.</p>"
            f"</div>"
            f"</div>"
            f"</div>"
        )

    return f"""
    <div class="strategy-explorer">
      <div class="strategy-tabs" role="tablist">
        {"".join(tab_buttons)}
      </div>
      {"".join(panels)}
    </div>
    {STRATEGY_TAB_JS}
    """


def build_plot_fragments(
    metrics: dict[str, Any],
    data_dir: Path,
    *,
    include_live_charts: bool = True,
) -> dict[str, str]:
    fragments: dict[str, str] = {}

    fragments["revenue_bar"] = fig_to_fragment(make_revenue_bar_chart(metrics), "chart-revenue")
    fragments["monthly_revenue"] = fig_to_fragment(make_monthly_revenue_chart(metrics), "chart-monthly")

    if not include_live_charts:
        fragments["strategy_explorer"] = ""
        fragments["daily_quantiles"] = ""
        return fragments

    try:
        bundles = run_all_strategy_bundles(data_dir, metrics)
        fragments["strategy_explorer"] = build_strategy_explorer_section(bundles)
        fragments["daily_quantiles"] = fig_to_fragment(
            make_daily_revenue_quantile_figure(bundles),
            "chart-daily-quantiles",
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        import warnings

        warnings.warn(f"Strategie-Explorer übersprungen: {exc}")
        fragments["strategy_explorer"] = ""
        fragments["daily_quantiles"] = ""

    return fragments


def _honest_takeaways(window: dict[str, str]) -> str:
    formula_box_style = (
        "background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;"
        "padding:0.9rem 1.1rem;margin:0.8rem 0;overflow-x:auto;"
    )
    milp_math = r"""
$$
\begin{aligned}
\max \quad & \sum_{t}\, \Delta t \left( p_t\,(d_t - c_t) \;-\; \mathrm{fee}\,(c_t + d_t) \;-\; \mathrm{deg}\,(c_t + d_t) \right) \\[4pt]
\text{u.d.N.}\quad & \mathrm{SoC}_{t+1} = \mathrm{SoC}_t + \Delta t\,\eta_c\,c_t - \Delta t\,\frac{d_t}{\eta_d} \\[2pt]
& 0 \le c_t \le P\,b_t, \quad 0 \le d_t \le P\,(1 - b_t), \quad b_t \in \{0,1\} \\[2pt]
& \mathrm{SoC}_{\min} \le \mathrm{SoC}_t \le \mathrm{SoC}_{\max}, \quad \mathrm{SoC}_0 = \mathrm{SoC}_N = \mathrm{SoC}_{\mathrm{start}}
\end{aligned}
$$
"""
    return (
        r"""
    <div class="insight">
      <strong>Der Kern ist ein kompaktes, schnelles MILP.</strong>
      Pro Slot \(t\): Ladeleistung \(c_t\), Entladeleistung \(d_t\), Ladezustand \(\mathrm{SoC}_t\)
      und eine Binärvariable \(b_t\) (laden oder entladen). Zielfunktion und beispielhafte Nebenbedingungen:
      <div style=\""""
        + formula_box_style
        + r"""">"""
        + milp_math
        + r"""</div>
      Für das 2-Monats-Fenster ist das <strong>ein</strong> MILP mit rund 8.800 Variablen (davon 1.464 binär)
      und rund 7.300 Nebenbedingungen. CBC löst es in gut einer Sekunde zur Optimalität. Der rollierende
      Tagesmodus zerlegt es stattdessen in Tagesscheiben mit je etwa 145 Variablen.
    </div>
    <div class="insight"><strong>Der Engpass ist die Struktur, nicht der Input.</strong> SoC, Leistung, Wirkungsgrad und im Schnitt etwa ein Zyklus pro Tag begrenzen, wie viel Spread überhaupt einsammelbar ist.</div>
    <div class="insight"><strong>Rangfolge schlägt Genauigkeit.</strong> Naive erreicht schon rund 89 % vom Oracle-Erlös, weil nur die Reihenfolge günstig/teuer zählt. Models direkt auf Spread trainieren könnte erfolgreicher sein.</div>
    <div class="insight"><strong>Oracle ist die Messlatte.</strong> Der Abstand von etwa 10 % ist das Maximum, das eine bessere Prognose überhaupt noch holen könnte.</div>
    <div class="insight"><strong>Kein Lookahead.</strong> Die echten Preise dürfen natürlich nie in die Optimierung, nur in die Abrechnung.</div>
    <div class="insight"><strong>Day-Ahead ist erst der Anfang.</strong> In dieser kleinen Konfiguration ohne Co-Location wirkt DA-Arbitrage noch überschaubar. Mit Intraday, Co-Location (PV/Wind), Regelleistung und realistischeren Restriktionen wird das Optimierungsproblem bestimmt komplexer.</div>
    """
    )


def _insight_items(insights: list[str]) -> str:
    return "\n".join(f'<div class="insight">{html.escape(t)}</div>' for t in insights)


def _kpi_cards(metrics: dict[str, Any]) -> str:
    strategies = metrics["strategies"]
    comparison = metrics["comparison"]
    cards = []
    for sid in STRATEGY_ORDER:
        s = strategies[sid]
        econ = s["economics"]
        share = comparison["share_of_oracle_pct"].get(sid)
        sub = f"{_fmt_pct(share)} von Oracle" if share is not None else "Obere Schranke"
        cards.append(
            f"""<div class="kpi-card {STRATEGY_CSS[sid]}">
  <div class="label">{html.escape(s["label_short_de"])}</div>
  <div class="value">{_fmt_int(econ["revenue_per_mw_per_year_eur"])}</div>
  <div class="sub">EUR/MW/a · {html.escape(sub)}</div>
</div>"""
        )
    return "\n".join(cards)


def render_index_html(
    metrics: dict[str, Any],
    fragments: dict[str, str],
    *,
    repo_url: str | None = None,
) -> str:
    meta = metrics["meta"]
    window = meta["window"]
    battery = meta["battery_and_costs"]
    repo_url = repo_url or "#"
    repo_btn = (
        f'<a class="btn btn-ghost" href="{html.escape(repo_url)}" target="_blank" rel="noopener">GitHub Repository</a>'
        if repo_url != "#"
        else ""
    )

    strategy_section = fragments.get("strategy_explorer", "")

    return f"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="description" content="Lern-Experiment: BESS Day-Ahead Dispatch mit LP/MILP und SMARD-Backtest." />
  <title>BESS Dispatch Lern-Experiment</title>
  <link rel="stylesheet" href="css/style.css" />
  <script src="{PLOTLY_CDN}" charset="utf-8"></script>
  {KATEX_HEAD}
</head>
<body>
  <header class="hero">
    <div class="container">
      <span class="hero-eyebrow">Lernprojekt · LP/MILP · BESS Day-Ahead</span>
      <h1>BESS Dispatch mit MILP-Optimierung</h1>
      <p class="hero-lead">
        Ein persönliches Lernprojekt: Batteriespeicher-Arbitrage am deutschen
        Day-Ahead-Markt als gemischt-ganzzahliges Optimierungsproblem, im Backtest
        mit echten SMARD-Preisen und kausalen Open-Meteo-Wetterdaten.
      </p>
      <div class="hero-actions">
        <a class="btn btn-primary" href="#modell">Das Modell</a>
        <a class="btn btn-ghost" href="#dispatch">Dispatch &amp; Arbitrage</a>
        {repo_btn}
      </div>
    </div>
  </header>

  <section id="pipeline">
    <div class="container">
      <p class="section-label">Überblick</p>
      <h2>Der Ablauf</h2>
      <p class="muted">
        Preisprognose erstellen, darauf den Fahrplan optimieren, mit den echten
        Preisen abrechnen. Der Optimierer sieht nie die echten Zukunftspreise.
      </p>
      <ol class="pipeline">
        <li>Daten<span>SMARD · Open-Meteo</span></li>
        <li>Forecast<span>kausal</span></li>
        <li>MILP<span>Dispatch</span></li>
        <li>Fahrplan<span>Laden / Entladen</span></li>
        <li>Abrechnung<span>echte Preise</span></li>
        <li>Auswertung<span>Erlös · Spreads</span></li>
      </ol>
    </div>
  </section>

  <section id="modell">
    <div class="container">
      <p class="section-label">Der Kern</p>
      <h2>Das Optimierungsmodell (MILP)</h2>
      <p>
        Pro Preis-Slot entscheidet ein gemischt-ganzzahliges lineares Programm (PuLP/CBC),
        wie viel geladen oder entladen wird. Ziel ist der maximale Nettoerlös über den Horizont,
        unter allen physikalischen Restriktionen des Speichers.
      </p>
      <div class="split">
        <div class="card">
          <p class="section-label">Zielfunktion &amp; Variablen</p>
          <p style="margin:0 0 0.75rem;font-size:0.95rem;">
            <strong>max</strong> Σ (Entladung · Preis − Ladung · Preis)
            − Handelskosten − Degradationskosten
          </p>
          <ul class="check-list">
            <li>Ladeleistung und Entladeleistung je Slot (kontinuierlich, MW)</li>
            <li>Ladezustand SoC je Slot (kontinuierlich, MWh)</li>
            <li>Binärvariable: laden oder entladen, nie gleichzeitig</li>
          </ul>
        </div>
        <div class="card">
          <p class="section-label">Restriktionen</p>
          <ul class="check-list">
            <li>Leistung ≤ {battery["power_mw"]:.0f} MW (Laden und Entladen)</li>
            <li>SoC zwischen Min und Max, kein Über-/Unterladen</li>
            <li>SoC-Dynamik mit getrenntem Lade-/Entlade-Wirkungsgrad (η ≈ {battery["efficiency_charge"] * battery["efficiency_discharge"]:.0%} Round-Trip)</li>
            <li>Netz-Import/Export-Grenzen</li>
            <li>SoC wird von Tag zu Tag übertragen (rollierender Backtest)</li>
          </ul>
        </div>
      </div>
      <p class="muted" style="margin-top:1.25rem;font-size:0.9rem;">
        Zeitauflösung folgt dem Markt: stündlich, ab dem Liefertag 01.10.2025 viertelstündlich.
        Jeder Slot rechnet mit seiner eigenen Schrittweite in SoC-Dynamik und Zielfunktion.
      </p>
    </div>
  </section>

  <section id="daten">
    <div class="container">
      <p class="section-label">Daten</p>
      <h2>Welche Daten reingehen</h2>
      <div class="split">
        <div class="card">
          <p class="section-label">SMARD Day-Ahead (DE-LU)</p>
          <p style="margin:0;font-size:0.95rem;">
            Realisierte Day-Ahead-Clearingpreise der Bundesnetzagentur. Sie sind die
            <strong>Abrechnungswahrheit</strong>: Der Fahrplan wird immer mit diesen echten
            Preisen bewertet, egal welche Prognose vorher benutzt wurde.
          </p>
        </div>
        <div class="card">
          <p class="section-label">Open-Meteo Wetter</p>
          <p style="margin:0;font-size:0.95rem;">
            Kausaler Input für die ML-Modelle: echte Wetter-<strong>Forecasts aus historischen
            Modellläufen</strong> (2 Tage vorher), also Vorhersagen die vor der Auktion (D-1 12:00)
            verfügbar waren, kein nachträglicher Ist-Zustand. Wind- und Solar-Indizes für DE,
            plus Kalender und Preis-Lags.
          </p>
        </div>
      </div>
    </div>
  </section>

  <section id="strategien">
    <div class="container">
      <p class="section-label">Strategien</p>
      <h2>Welche Modelle ich probiert habe und warum</h2>
      <p>
        Alle vier fahren denselben MILP-Dispatch. Der Unterschied ist nur, welche
        <strong>Preisprognose</strong> als Input reingeht. So lässt sich isolieren, wie viel
        die Prognosequalität am Ende wirklich bringt.
      </p>
      <ul class="check-list">
        <li><strong style="color:#7c3aed">Oracle</strong>: kennt die echten Preise (Perfect Foresight). Kein realer Modus, sondern die obere Schranke, mehr geht mit diesem Speicher nicht.</li>
        <li><strong style="color:#64748b">Naive</strong>: Prognose = Mittel derselben Uhrzeit der letzten 72 h. Simpelste kausale Baseline, um zu sehen wie weit man ohne ML kommt.</li>
        <li><strong style="color:#ea580c">Ridge + Open-Meteo</strong>: lineare Regression auf Wetter, Kalender und Preis-Lags. Zeigt, ob ein einfaches, transparentes Modell die Rangfolge trifft.</li>
        <li><strong style="color:#0d9488">HistGBM + Open-Meteo</strong>: Gradient Boosting auf denselben Features, fängt nichtlineare Wetter- und Zeit-Interaktionen, die Ridge nicht sieht.</li>
      </ul>
    </div>
  </section>

  <section id="annahmen">
    <div class="container split">
      <div>
        <p class="section-label">Annahmen</p>
        <h2>Die wichtigsten Annahmen</h2>
        <ul class="check-list">
          <li><strong>Price-Taker:</strong> alle geplanten MW clearen zum Clearingpreis, kein Gebotsmodell und kein Teil-Clearing</li>
          <li>Abrechnung immer mit echten SMARD-Preisen, auch bei Prognosefehlern</li>
          <li>Getrennter Lade-/Entlade-Wirkungsgrad, kein Selbstentladeverlust über die Zeit</li>
          <li>Feste Handels- und Degradationskosten pro MWh Durchsatz</li>
          <li>Ergebnisse aus 2 Monaten, auf EUR/MW/a <em>hochgerechnet</em></li>
        </ul>
      </div>
      <div class="card">
        <p class="section-label">Anlagefall</p>
        <p style="margin:0;font-weight:600;">{html.escape(window["dispatch_start"])} – {html.escape(window["dispatch_end"])}</p>
        <p class="muted" style="margin-top:0.75rem;font-size:0.9rem;">
          {battery["power_mw"]:.0f} MW / {battery["capacity_mwh"]:.0f} MWh ·
          η ≈ {battery["efficiency_charge"] * battery["efficiency_discharge"]:.0%}<br />
          Handel {battery["trading_fee_eur_per_mwh"]} EUR/MWh ·
          Degradation {battery["degradation_cost_eur_per_mwh_throughput"]} EUR/MWh
        </p>
      </div>
    </div>
  </section>

  <section id="ergebnisse">
    <div class="container">
      <p class="section-label">Ergebnisse</p>
      <h2>Was die vier Strategien verdienen</h2>
      <p>
        Absolute EUR/MW/a sind aus 2 Monaten hochgerechnet, also als Größenordnung zu lesen.
        Interessant ist der <strong>Abstand zwischen den Strategien</strong>: wie weit kommt eine
        einfache Prognose an Oracle heran, und wie viel legen die ML-Modelle noch drauf?
      </p>
      <div class="card-grid">
        {_kpi_cards(metrics)}
      </div>

      <div class="chart-wrap">
        <h3>EUR/MW/a nach Strategie</h3>
        {fragments.get("revenue_bar", "")}
      </div>

      <div class="chart-wrap" style="margin-top:1.5rem;">
        <h3>Täglicher Nettoerlös nach Strategie (Quantile)</h3>
        {fragments.get("daily_quantiles", "")}
        <p class="chart-caption">
          Dünner Balken: Q10–Q90. Dicker Balken: Q25–Q75. Raute: Median.
          So sieht man Streuung und ob eine Strategie öfter schlechte Tage hat.
        </p>
      </div>
    </div>
  </section>

  <section id="dispatch">
    <div class="container">
      <p class="section-label">Dispatch &amp; Arbitrage</p>
      <h2>Was der Optimierer macht</h2>
      <p>
        Strategie wählen und drei Sichten auf denselben Fahrplan ansehen:
        der volle Zeitraum mit Preis, SoC und kumuliertem Erlös; die FIFO-Heatmap
        (zu welchem Preis wurde gekauft und wieder verkauft); die Verteilung der
        Netto-Spreads je MWh nach Kosten.
      </p>
      {strategy_section}
    </div>
  </section>

  <section id="takeaways">
    <div class="container">
      <p class="section-label">Takeaways</p>
      <h2>Was ich daraus mitnehme</h2>
      <div class="insights">
        {_honest_takeaways(window)}
      </div>
    </div>
  </section>

  <section id="grenzen">
    <div class="container">
      <p class="section-label">Grenzen</p>
      <h2>Was noch nicht modelliert ist</h2>
      <p class="muted">
        Der Fokus liegt auf dem Day-Ahead-Dispatch als simpler Prototyp zum Aufbau meines intuitiven Verständnis. Vieles, was ein echtes
        Erlösmodell braucht, ist noch weggelassen.
      </p>
      <ul class="limit-list">
        <li><strong>Kein Gebotsmodell (Price-Taker):</strong> alle geplanten MW clearen zum Clearingpreis. Um das real immer zu erreichen, müsste man extrem aggressiv bieten (kaufen am Preislimit, verkaufen am Minimum) und würde trotzdem nicht immer clearen. Teil-Clearing und Auktionsrisiko fehlen.</li>
        <li><strong>Kein Marktimpact:</strong> die eigenen Gebote bewegen den Preis nicht. Bei 50 MW in DE-LU ist das eine angemessene Vereinfachung, größere Positionen würden den Clearingpreis verschieben.</li>
        <li><strong>Nur Day-Ahead:</strong> kein Intraday, keine Ausgleichsenergie, kein Bilanzkreis.</li>
        <li><strong>Keine weiteren Erlösquellen:</strong> Regelleistung, Netzentgelte, Co-Location mit PV/Wind fehlen.</li>
        <li><strong>Kurzes Fenster:</strong> 2 Monate, keine Saisonalität über das Jahr.</li>
      </ul>
    </div>
  </section>

  <footer>
    <div class="container">
      <p class="muted" style="margin:0 0 0.5rem;">
        Datenquellen: Bundesnetzagentur | SMARD.de (CC BY 4.0) und Open-Meteo.com (CC BY 4.0).
      </p>
      <p class="muted" style="margin:0 0 0.5rem;">
        Alle Plots und Kennzahlen sind eigene Berechnungen auf Basis dieser Daten.
      </p>
      <p class="muted" style="margin:0 0 0.5rem;">
        Kein offizielles Ergebnis der genannten Datenanbieter.
      </p>
      <p class="muted" style="margin:0 0 0.5rem;">Abrufdatum der verwendeten Daten: 04.07.2026</p>
      <p class="muted" style="margin:0;">Projekt: nicht-kommerzieller Prototyp</p>
    </div>
  </footer>
</body>
</html>
"""


def build_github_pages(
    metrics_path: Path,
    docs_dir: Path,
    data_dir: Path,
    *,
    repo_url: str | None = None,
    include_live_charts: bool = True,
) -> Path:
    metrics = load_metrics(metrics_path)
    fragments = build_plot_fragments(metrics, data_dir, include_live_charts=include_live_charts)
    html_content = render_index_html(metrics, fragments, repo_url=repo_url)

    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "css").mkdir(exist_ok=True)

    index_path = docs_dir / "index.html"
    index_path.write_text(html_content, encoding="utf-8")
    return index_path
