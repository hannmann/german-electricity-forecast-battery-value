from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import BatteryConfig


def optimize_day(prices: np.ndarray, config: BatteryConfig | None = None) -> pd.DataFrame:
    """Solve one daily price-taking battery schedule as a mixed-integer LP."""
    config = config or BatteryConfig()
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1 or prices.size == 0 or not np.isfinite(prices).all():
        raise ValueError("prices must be a non-empty, finite one-dimensional array")
    n = prices.size
    eta = np.sqrt(config.round_trip_efficiency)

    charge = slice(0, n)
    discharge = slice(n, 2 * n)
    soc = slice(2 * n, 3 * n + 1)
    mode = slice(3 * n + 1, 4 * n + 1)
    n_variables = 4 * n + 1

    objective = np.zeros(n_variables)
    objective[charge] = prices + config.degradation_eur_per_mwh_throughput
    objective[discharge] = -prices + config.degradation_eur_per_mwh_throughput

    lower = np.zeros(n_variables)
    upper = np.full(n_variables, np.inf)
    upper[charge] = config.power_mw
    upper[discharge] = config.power_mw
    upper[soc] = config.capacity_mwh
    upper[mode] = 1.0
    lower[2 * n] = upper[2 * n] = config.initial_soc_mwh
    lower[3 * n] = upper[3 * n] = config.final_soc_mwh

    equality = np.zeros((n, n_variables))
    for t in range(n):
        equality[t, 2 * n + t + 1] = 1.0
        equality[t, 2 * n + t] = -1.0
        equality[t, t] = -eta
        equality[t, n + t] = 1.0 / eta

    exclusivity = np.zeros((2 * n, n_variables))
    exclusivity_upper = np.zeros(2 * n)
    for t in range(n):
        # charge <= P * mode
        exclusivity[2 * t, t] = 1.0
        exclusivity[2 * t, 3 * n + 1 + t] = -config.power_mw
        # discharge <= P * (1 - mode)
        exclusivity[2 * t + 1, n + t] = 1.0
        exclusivity[2 * t + 1, 3 * n + 1 + t] = config.power_mw
        exclusivity_upper[2 * t + 1] = config.power_mw

    constraints = [
        LinearConstraint(equality, np.zeros(n), np.zeros(n)),
        LinearConstraint(exclusivity, -np.inf, exclusivity_upper),
    ]
    integrality = np.zeros(n_variables)
    integrality[mode] = 1
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options={"time_limit": 15.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Battery optimization failed: {result.message}")

    solution = result.x
    return pd.DataFrame(
        {
            "charge_mwh": solution[charge],
            "discharge_mwh": solution[discharge],
            "soc_start_mwh": solution[soc][:-1],
            "soc_end_mwh": solution[soc][1:],
        }
    )


def simulate_battery_strategies(
    frame: pd.DataFrame,
    forecast_columns: list[str] | tuple[str, ...],
    config: BatteryConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = config or BatteryConfig()
    rows: list[pd.DataFrame] = []
    strategy_columns = {column: column for column in forecast_columns}
    strategy_columns["perfect_foresight"] = "price_eur_mwh"

    for delivery_date, day in frame.groupby("delivery_date", observed=True, sort=True):
        actual = day["price_eur_mwh"].to_numpy(dtype=float)
        for strategy, forecast_column in strategy_columns.items():
            schedule = optimize_day(day[forecast_column].to_numpy(dtype=float), config)
            schedule.index = day.index
            schedule["timestamp_utc"] = day.index
            schedule["delivery_date"] = delivery_date
            schedule["strategy"] = strategy
            schedule["actual_price_eur_mwh"] = actual
            schedule["gross_revenue_eur"] = actual * (
                schedule["discharge_mwh"] - schedule["charge_mwh"]
            )
            schedule["degradation_cost_eur"] = config.degradation_eur_per_mwh_throughput * (
                schedule["charge_mwh"] + schedule["discharge_mwh"]
            )
            schedule["net_revenue_eur"] = (
                schedule["gross_revenue_eur"] - schedule["degradation_cost_eur"]
            )
            eta = np.sqrt(config.round_trip_efficiency)
            internal_throughput = eta * schedule["charge_mwh"] + schedule["discharge_mwh"] / eta
            schedule["equivalent_cycles"] = internal_throughput / (2 * config.capacity_mwh)
            rows.append(schedule.reset_index(drop=True))

        no_storage = pd.DataFrame(
            {
                "timestamp_utc": day.index,
                "delivery_date": delivery_date,
                "strategy": "no_storage",
                "charge_mwh": 0.0,
                "discharge_mwh": 0.0,
                "soc_start_mwh": config.initial_soc_mwh,
                "soc_end_mwh": config.initial_soc_mwh,
                "actual_price_eur_mwh": actual,
                "gross_revenue_eur": 0.0,
                "degradation_cost_eur": 0.0,
                "net_revenue_eur": 0.0,
                "equivalent_cycles": 0.0,
            }
        )
        rows.append(no_storage)

    schedules = pd.concat(rows, ignore_index=True)
    summary = (
        schedules.groupby("strategy", observed=True)
        .agg(
            gross_revenue_eur=("gross_revenue_eur", "sum"),
            degradation_cost_eur=("degradation_cost_eur", "sum"),
            net_revenue_eur=("net_revenue_eur", "sum"),
            equivalent_cycles=("equivalent_cycles", "sum"),
            charged_mwh=("charge_mwh", "sum"),
            discharged_mwh=("discharge_mwh", "sum"),
        )
        .reset_index()
    )
    oracle_value = float(
        summary.loc[summary["strategy"] == "perfect_foresight", "net_revenue_eur"].iloc[0]
    )
    summary["share_of_perfect_foresight"] = summary["net_revenue_eur"] / oracle_value
    for key, value in asdict(config).items():
        summary[key] = value
    return schedules, summary
