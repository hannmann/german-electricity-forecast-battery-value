from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_START = "2021-01-01"
DATA_END = "2025-01-01"
LOCAL_TIMEZONE = "Europe/Berlin"


@dataclass(frozen=True)
class SmardSeries:
    name: str
    filter_id: int
    region: str
    unit: str
    availability: str
    allowed_in_primary_forecast: bool


SMARD_SERIES: tuple[SmardSeries, ...] = (
    SmardSeries(
        "price_eur_mwh",
        4169,
        "DE-LU",
        "EUR/MWh",
        "Day-ahead clearing result; target variable.",
        False,
    ),
    SmardSeries(
        "forecast_load_mwh",
        411,
        "DE",
        "MWh/h",
        "Day-ahead load forecast required by 10:00 D-1; downloaded series may contain revisions.",
        True,
    ),
)


PRIMARY_FEATURES: tuple[str, ...] = (
    "price_lag_24h",
    "price_lag_168h",
    "price_rolling_mean_7d",
    "price_rolling_std_7d",
    "forecast_load_mwh",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_public_holiday",
)


@dataclass(frozen=True)
class BatteryConfig:
    power_mw: float = 1.0
    capacity_mwh: float = 2.0
    round_trip_efficiency: float = 0.90
    initial_soc_mwh: float = 1.0
    final_soc_mwh: float = 1.0
    degradation_eur_per_mwh_throughput: float = 2.5
