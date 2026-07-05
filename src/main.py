"""
BESS Revenue Model — Einstiegspunkt.

Ausführen vom Projektroot:
    python src/main.py
    python src/main.py --mode naive
    python src/main.py --config configs/default.yaml --mode oracle
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from case_config import (  # noqa: E402
    DEFAULT_CASE_CONFIG,
    load_case_config,
    with_naive_forecast_backtest,
    with_oracle_upper_bound,
)
from data_loader import print_simulation_mode_banner  # noqa: E402
from data_loader import load_prices  # noqa: E402
from economics import calculate_revenue  # noqa: E402
from model import build_model  # noqa: E402
from naive_backtest import run_naive_forecast_backtest  # noqa: E402
from plots import create_dispatch_plot, save_results  # noqa: E402
from solver import solve  # noqa: E402


def print_summary(config, price_data, economics, result) -> None:
    b = config.battery
    c = config.costs
    print(f"\n{'=' * 60}")
    print(f"Projekt: {config.name}")
    print(f"Zeitraum: {price_data.prices.index[0]} -> {price_data.prices.index[-1]}")
    print(f"Schritte: {len(price_data.prices):,} | Auflösung: {price_data.resolution_summary}")
    print(f"Modus: {config.simulation.mode}")
    print(f"Batterie: {b.power_mw} MW / {b.capacity_mwh} MWh | Zyklischer SoC: {b.cyclic_soc}")
    print(f"Kosten: Handel {c.trading_fee_eur_per_mwh} EUR/MWh | Degradation {c.degradation_cost_eur_per_mwh_throughput} EUR/MWh")
    print(f"{'-' * 60}")
    print(f"Bruttoerlös:           {economics.gross_revenue_eur:>12,.0f} EUR")
    print(f"Handelskosten:         {economics.trading_costs_eur:>12,.0f} EUR")
    print(f"Degradationskosten:    {economics.degradation_costs_eur:>12,.0f} EUR")
    print(f"Nettoerlös:            {economics.net_revenue_eur:>12,.0f} EUR")
    print(f"{'-' * 60}")
    print(f"Vollzyklen:            {economics.full_equivalent_cycles:>12.2f}")
    print(f"Negativpreis-Anteil:   {economics.negative_price_share_pct:>11.1f} %  ({economics.negative_price_hours:.0f} h)")
    print(f"Ø Day-Ahead-Preis:     {economics.avg_price_eur_per_mwh:>11.2f} EUR/MWh")
    print(f"Erlös/MW/Jahr:         {economics.revenue_per_mw_per_year_eur:>12,.0f} EUR/MW/a")
    print(f"Erlös/MWh Kapazität/J: {economics.revenue_per_mwh_capacity_per_year_eur:>12,.0f} EUR/MWh/a")
    print(f"Solver-Zielfunktion:   {result.objective_eur:>12,.0f} EUR")
    print(f"{'=' * 60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="BESS Day-Ahead Backtest")
    parser.add_argument(
        "--config",
        default=str(ROOT_DIR / DEFAULT_CASE_CONFIG),
        help="YAML-Anlagefall (Battery, Kosten, Fenster)",
    )
    parser.add_argument(
        "--mode",
        choices=("oracle", "naive"),
        default="oracle",
        help="Laufmodus / Strategie (nicht in der YAML)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    data_dir = ROOT_DIR / "data"
    results_dir = ROOT_DIR / "results"

    case = load_case_config(config_path)
    if args.mode == "naive":
        config = with_naive_forecast_backtest(case)
    else:
        config = with_oracle_upper_bound(case)

    print_simulation_mode_banner(config)
    price_data = load_prices(config, data_dir)

    print(f"Lade Preise ... {len(price_data.prices):,} Schritte ({price_data.resolution_summary})")

    if config.simulation.is_naive_forecast_backtest:
        if config.forecast is None:
            raise ValueError("Naive-Forecast-Modus erfordert einen 'forecast'-Block in der Case-Config.")
        print("Naive-Forecast-Backtest (täglich rollierend) ...")
        result, economics, forecast_series, _ = run_naive_forecast_backtest(
            config,
            price_data,
            config.forecast,
            backtest_start=config.simulation.start,
            backtest_end=config.simulation.end,
        )
        title_suffix = "[Naive Forecast Backtest]"
    else:
        print("Optimierung läuft (bei Jahresbacktests kann das einige Minuten dauern) ...")
        dispatch = build_model(price_data.prices, config, dt_hours=price_data.dt_hours)
        result = solve(dispatch)
        economics = calculate_revenue(result, config)
        forecast_series = None
        title_suffix = "[Oracle Upper Bound]"

    fig = create_dispatch_plot(
        result,
        economics,
        title_suffix=title_suffix,
        forecast_prices=forecast_series,
    )
    save_results(result, economics, results_dir, fig=fig, config=config, price_data=price_data)

    print_summary(config, price_data, economics, result)
    print(f"Ergebnisse: {results_dir}")


if __name__ == "__main__":
    main()
