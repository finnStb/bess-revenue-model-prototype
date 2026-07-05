"""Konfiguration und Datenladen für das BESS-Dispatch-Modell."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

BERLIN = ZoneInfo("Europe/Berlin")
# Liefertag: ab hier liefert SDAC Day-Ahead in 15-min-MTU (EPEX, seit 01.10.2025)
DE_LU_DAY_AHEAD_QH_DELIVERY_START = pd.Timestamp("2025-10-01", tz=BERLIN)

SMARD_PRICE_CSV_PATTERN = re.compile(
    r"^smard_day_ahead_DE-LU_(?:quarterhour_)?(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv$"
)

ORACLE_UPPER_BOUND_MODE = "oracle_upper_bound"
NAIVE_FORECAST_MODE = "naive_forecast_backtest"
LEGACY_BACKTEST_MODE = "backtest"  # alias → oracle_upper_bound


@dataclass(frozen=True)
class BatteryConfig:
    capacity_mwh: float
    power_mw: float
    efficiency_charge: float
    efficiency_discharge: float
    soc_min_fraction: float
    soc_max_fraction: float
    initial_soc_fraction: float
    cyclic_soc: bool = False

    @property
    def soc_min_mwh(self) -> float:
        return self.capacity_mwh * self.soc_min_fraction

    @property
    def soc_max_mwh(self) -> float:
        return self.capacity_mwh * self.soc_max_fraction

    @property
    def initial_soc_mwh(self) -> float:
        return self.capacity_mwh * self.initial_soc_fraction


@dataclass(frozen=True)
class GridConfig:
    max_export_mw: float
    max_import_mw: float


@dataclass(frozen=True)
class MarketConfig:
    markets: list[str]


@dataclass(frozen=True)
class CostsConfig:
    trading_fee_eur_per_mwh: float
    degradation_cost_eur_per_mwh_throughput: float


@dataclass(frozen=True)
class ForecastConfig:
    method: str
    lookback_hours: int
    auction_hour: int
    auction_minute: int


@dataclass(frozen=True)
class SimulationConfig:
    timestep_hours: float | str
    start: str
    end: str
    data_source: str
    price_csv: str | None
    mode: str | None = None
    price_input: str | None = None
    decision_timing: str | None = None
    description: str | None = None

    @property
    def is_oracle_upper_bound(self) -> bool:
        return self.mode in (ORACLE_UPPER_BOUND_MODE, LEGACY_BACKTEST_MODE)

    @property
    def is_naive_forecast_backtest(self) -> bool:
        return self.mode == NAIVE_FORECAST_MODE


@dataclass(frozen=True)
class PriceSeries:
    """Preiszeitreihe plus zugehörige Schrittweiten für die Optimierung."""

    prices: pd.Series
    dt_hours: np.ndarray

    @property
    def total_hours(self) -> float:
        return float(self.dt_hours.sum())

    @property
    def resolution_summary(self) -> str:
        unique_dt = sorted({round(float(x), 4) for x in self.dt_hours})
        if unique_dt == [1.0]:
            return "hourly"
        if unique_dt == [0.25]:
            return "quarterhour"
        return f"mixed ({', '.join(str(d) for d in unique_dt)} h)"


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    standalone: bool
    co_location: str | None
    battery: BatteryConfig
    grid: GridConfig
    market: MarketConfig
    costs: CostsConfig
    simulation: SimulationConfig
    forecast: ForecastConfig | None = None


def load_config(path: str | Path) -> ProjectConfig:
    """YAML-Config laden und in typisierte Dataclasses überführen."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    battery_raw = raw["battery"]
    return ProjectConfig(
        name=raw["project"]["name"],
        standalone=raw["project"]["standalone"],
        co_location=raw["project"].get("co_location"),
        battery=BatteryConfig(
            capacity_mwh=battery_raw["capacity_mwh"],
            power_mw=battery_raw["power_mw"],
            efficiency_charge=battery_raw["efficiency_charge"],
            efficiency_discharge=battery_raw["efficiency_discharge"],
            soc_min_fraction=battery_raw["soc_min_fraction"],
            soc_max_fraction=battery_raw["soc_max_fraction"],
            initial_soc_fraction=battery_raw["initial_soc_fraction"],
            cyclic_soc=battery_raw.get("cyclic_soc", False),
        ),
        grid=GridConfig(**raw["grid"]),
        market=MarketConfig(**raw["market"]),
        costs=_load_costs_config(raw),
        simulation=_load_simulation_config(raw["simulation"]),
        forecast=_load_forecast_config(raw.get("forecast")),
    )


def _load_forecast_config(raw: dict[str, Any] | None) -> ForecastConfig | None:
    if not raw:
        return None
    return ForecastConfig(
        method=raw.get("method", "naive_same_slot_mean"),
        lookback_hours=int(raw.get("lookback_hours", 72)),
        auction_hour=int(raw.get("auction_hour", 12)),
        auction_minute=int(raw.get("auction_minute", 0)),
    )


def _load_simulation_config(raw: dict[str, Any]) -> SimulationConfig:
    mode = raw.get("mode")
    if mode == LEGACY_BACKTEST_MODE:
        mode = ORACLE_UPPER_BOUND_MODE
    return SimulationConfig(
        mode=mode,
        timestep_hours=raw["timestep_hours"],
        start=raw["start"],
        end=raw["end"],
        data_source=raw["data_source"],
        price_csv=raw.get("price_csv"),
        price_input=raw.get("price_input"),
        decision_timing=raw.get("decision_timing"),
        description=raw.get("description"),
    )


def print_simulation_mode_banner(config: ProjectConfig) -> None:
    """Klarstellung Oracle vs. andere Modi — für Konsole/Notebook."""
    sim = config.simulation
    if sim.mode is None:
        print(
            "\n*** CASE CONFIG ***\n"
            "Anlagefall geladen — Laufmodus noch nicht gesetzt.\n"
            "z.B. main.py --mode oracle|naive oder case_config.with_oracle_upper_bound().\n"
        )
        return
    if sim.is_oracle_upper_bound:
        print(
            "\n*** ORACLE UPPER BOUND ***\n"
            "Perfect-foresight auf historische DA-Preise.\n"
            "Ergebnis = theoretisches Maximum — nicht live handelbar.\n"
            f"price_input={sim.price_input} | decision_timing={sim.decision_timing}\n"
            "Annahme: Price-Taker — alle optimierten MW clearen zum Clearingpreis "
            "(keine Gebotskurve, kein Nicht-Clearing).\n"
        )
        if sim.description:
            print(f"Hinweis: {sim.description.strip()}\n")
    elif sim.is_naive_forecast_backtest:
        fc = config.forecast
        print(
            "\n*** NAIVE FORECAST BACKTEST ***\n"
            "Optimierung auf Prognose, Abrechnung mit echten DA-Preisen.\n"
            f"Forecast: Mittel gleicher Slot, {fc.lookback_hours}h vor Auktion "
            f"({fc.auction_hour:02d}:{fc.auction_minute:02d} D-1)\n"
            "Annahme: Price-Taker — alle optimierten MW clearen zum Clearingpreis "
            "(keine Gebotskurve, kein Nicht-Clearing).\n"
        )
        if sim.description:
            print(f"Hinweis: {sim.description.strip()}\n")
    else:
        print(f"\nSimulationsmodus: {sim.mode}\n")


def _load_costs_config(raw: dict[str, Any]) -> CostsConfig:
    if "costs" in raw:
        return CostsConfig(**raw["costs"])
    # Rückwärtskompatibel: trading_fee unter market
    market = raw.get("market", {})
    return CostsConfig(
        trading_fee_eur_per_mwh=float(market.get("trading_fee_eur_per_mwh", 0.0)),
        degradation_cost_eur_per_mwh_throughput=0.0,
    )


def _slice_simulation_window(prices: pd.Series, start: str, end: str) -> pd.Series:
    start_ts = pd.Timestamp(start, tz=BERLIN)
    end_ts = pd.Timestamp(end, tz=BERLIN) + pd.Timedelta(days=1)
    sliced = prices.loc[start_ts:end_ts]
    if sliced.empty:
        raise ValueError(f"Keine Preisdaten im Zeitraum {start} bis {end}.")
    # letzter Punkt ist Ende des letzten Intervalls, nicht Start des Folgetags
    return sliced.iloc[:-1] if len(sliced) > 1 else sliced


def _dt_hours_from_index(index: pd.DatetimeIndex) -> np.ndarray:
    """Schrittweite je Intervall aus dem Zeitindex ableiten."""
    if len(index) == 0:
        raise ValueError("Leerer Zeitindex.")
    if len(index) == 1:
        return np.array([1.0])

    deltas = index.to_series().diff().iloc[1:].dt.total_seconds() / 3600.0
    dt = deltas.to_numpy(dtype=float)
    dt = np.append(dt, dt[-1])
    return dt


def _split_and_resample_de_lu(indexed: pd.DataFrame) -> pd.DataFrame:
    """Stündlich vor 01.10.2025, 15-min ab 01.10.2025 (SDAC/EPEX)."""
    if indexed.empty:
        raise ValueError("Leere Zeitreihe.")

    indexed = indexed.sort_index()
    cutoff = DE_LU_DAY_AHEAD_QH_DELIVERY_START

    pre = indexed[indexed.index < cutoff]
    post = indexed[indexed.index >= cutoff]

    parts: list[pd.DataFrame] = []
    if len(pre) > 0:
        parts.append(pre.resample("h").first().dropna(how="all"))
    if len(post) > 0:
        parts.append(post)

    combined = pd.concat(parts).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def apply_de_lu_delivery_resolution_df(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """
    DE-LU Lieferauflösung für tabellarische SMARD-Daten.

    SMARD quarterhour-Rohdaten enthalten vor dem Stichtag oft 4 identische
    Viertelstundenwerte pro Stunde — diese werden auf echte Stunden reduziert.
    """
    if df.empty:
        raise ValueError("Leerer DataFrame.")

    work = df.copy()
    ts = pd.to_datetime(work[timestamp_col], utc=True)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(BERLIN)
    else:
        ts = ts.dt.tz_convert(BERLIN)

    value_cols = [c for c in work.columns if c != timestamp_col]
    indexed = work[value_cols].set_index(ts).sort_index()
    resolved = _split_and_resample_de_lu(indexed)

    out = resolved.reset_index(names=timestamp_col)
    out[timestamp_col] = out[timestamp_col].dt.tz_convert(BERLIN)
    return out


def apply_de_lu_day_ahead_resolution(prices: pd.Series) -> PriceSeries:
    """
    DE-LU Day-Ahead: stündlich vor 01.10.2025, 15-min ab 01.10.2025 (SDAC/EPEX).

    SMARD quarterhour-CSV enthält vor dem Stichtag oft 4 identische Viertelstunden-
    Preise pro Stunde — diese werden auf echte Stunden zusammengeführt.
    """
    if prices.empty:
        raise ValueError("Leere Preiszeitreihe.")

    frame = prices.to_frame()
    resolved = _split_and_resample_de_lu(frame)
    combined = resolved.iloc[:, 0]
    combined.name = prices.name or "price_eur_per_mwh"

    return PriceSeries(prices=combined, dt_hours=_dt_hours_from_index(combined.index))


def _uniform_timestep_hours(config: SimulationConfig) -> float:
    ts = config.timestep_hours
    if isinstance(ts, str):
        if ts == "auto":
            return 1.0
        raise ValueError(f"Unbekanntes timestep_hours: {ts}")
    return float(ts)


def _parse_smard_price_csv_dates(path: Path) -> tuple[date, date] | None:
    match = SMARD_PRICE_CSV_PATTERN.match(path.name)
    if not match:
        return None
    return date.fromisoformat(match.group(1)), date.fromisoformat(match.group(2))


def resolve_smard_price_csv_path(
    raw_dir: Path,
    configured: str | None = None,
    *,
    sim_start: str | None = None,
    sim_end: str | None = None,
) -> Path:
    """
    SMARD-Preis-CSV auflösen.

    ``price_csv: auto`` (oder leer) wählt die beste passende Datei in ``data/raw/``.
    Explizite Dateinamen werden genutzt, wenn vorhanden; sonst Fallback auf Auto.
    """
    if configured and configured not in ("auto", ""):
        explicit = raw_dir / configured
        if explicit.exists():
            return explicit

    candidates = list(raw_dir.glob("smard_day_ahead_DE-LU_*.csv"))
    if not candidates:
        missing = f" ({configured} fehlt)" if configured and configured not in ("auto", "") else ""
        raise FileNotFoundError(
            f"Keine SMARD-Preis-CSV in {raw_dir}{missing}. Zuerst:\n"
            "  python scripts/download_smard_day_ahead.py"
        )

    modern = [p for p in candidates if "_quarterhour_" not in p.name]
    pool = modern or candidates

    parsed: list[tuple[date, date, Path]] = []
    for path in pool:
        date_range = _parse_smard_price_csv_dates(path)
        if date_range:
            parsed.append((date_range[0], date_range[1], path))

    if not parsed:
        return sorted(pool)[-1]

    need_start = date.fromisoformat(sim_start) if sim_start else None
    need_end = date.fromisoformat(sim_end) if sim_end else None
    if need_start and need_end:
        covering = [
            (end_d, end_d - start_d, path)
            for start_d, end_d, path in parsed
            if start_d <= need_start and end_d >= need_end
        ]
        if covering:
            covering.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return covering[0][2]

    parsed.sort(key=lambda item: (item[1], item[1] - item[0]), reverse=True)
    return parsed[0][2]


def _effective_load_start(config: ProjectConfig) -> str:
    """Ladestart inkl. Forecast-Warmup für naive Backtests."""
    start = config.simulation.start
    if config.simulation.is_naive_forecast_backtest and config.forecast is not None:
        from forecast import warmup_load_start

        warmup = warmup_load_start(
            config.simulation.start,
            config.forecast.lookback_hours,
            config.forecast.auction_hour,
            config.forecast.auction_minute,
        )
        return min(pd.Timestamp(start, tz=BERLIN), warmup).strftime("%Y-%m-%d")
    return start


def load_prices(config: ProjectConfig, data_dir: Path, *, verbose: bool = True) -> PriceSeries:
    """Preiszeitreihe laden und für Dispatch-Auflösung vorbereiten."""
    if config.simulation.data_source == "csv":
        raw_dir = data_dir / "raw"
        load_start = _effective_load_start(config)
        csv_path = resolve_smard_price_csv_path(
            raw_dir,
            config.simulation.price_csv,
            sim_start=load_start,
            sim_end=config.simulation.end,
        )
        if verbose:
            configured = config.simulation.price_csv
            if configured and configured not in ("auto", "") and configured != csv_path.name:
                print(f"Hinweis: {configured} nicht gefunden — nutze {csv_path.name}")
            else:
                print(f"Preis-CSV: {csv_path.name}")

        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(BERLIN)
        else:
            df["timestamp"] = df["timestamp"].dt.tz_convert(BERLIN)
        raw = df.set_index("timestamp")["price_eur_per_mwh"].sort_index()
        sliced = _slice_simulation_window(raw, load_start, config.simulation.end)

        if config.simulation.timestep_hours == "auto":
            return apply_de_lu_day_ahead_resolution(sliced)

        dt = _uniform_timestep_hours(config.simulation)
        freq = f"{int(round(dt * 60))}min"
        resampled = sliced.resample(freq).first().dropna()
        return PriceSeries(prices=resampled, dt_hours=np.full(len(resampled), dt))

    synth_config = config
    load_start = _effective_load_start(config)
    if load_start != config.simulation.start:
        synth_config = replace(
            config,
            simulation=replace(config.simulation, start=load_start),
        )
    synthetic = generate_synthetic_prices(synth_config)
    dt = _uniform_timestep_hours(config.simulation)
    return PriceSeries(prices=synthetic, dt_hours=np.full(len(synthetic), dt))


def generate_synthetic_prices(config: ProjectConfig) -> pd.Series:
    """
    Realistische Day-Ahead-ähnliche Preise für Prototyp/Backtests.

    Muster: morgendlicher Peak, mittäglicher PV-Dip, abendlicher Peak,
    Wochenend-Effekt, Zufallsrauschen.
    """
    dt = _uniform_timestep_hours(config.simulation)
    index = pd.date_range(
        start=config.simulation.start,
        end=config.simulation.end,
        freq=f"{int(round(dt * 60))}min",
        inclusive="left",
        tz=BERLIN,
    )
    n = len(index)
    hours = index.hour + index.minute / 60

    # Basis: typisches deutsches Preisprofil (EUR/MWh)
    base = (
        45
        + 25 * np.sin(2 * np.pi * (hours - 6) / 24)
        + 15 * np.exp(-0.5 * ((hours - 8) / 2) ** 2)
        - 20 * np.exp(-0.5 * ((hours - 13) / 3) ** 2)
        + 20 * np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
    )

    weekend_discount = np.where(index.dayofweek >= 5, -8, 0)
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, 5, size=n)

    prices = np.clip(base + weekend_discount + noise, 5, 250)
    return pd.Series(prices, index=index, name="price_eur_per_mwh")
