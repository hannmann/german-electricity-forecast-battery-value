from __future__ import annotations

import numpy as np

from power_value.battery import optimize_day
from power_value.config import BatteryConfig


def test_battery_respects_power_soc_and_terminal_constraints() -> None:
    prices = np.array([20.0] * 8 + [100.0] * 8 + [40.0] * 8)
    config = BatteryConfig()
    schedule = optimize_day(prices, config)
    assert schedule["charge_mwh"].max() <= config.power_mw + 1e-7
    assert schedule["discharge_mwh"].max() <= config.power_mw + 1e-7
    assert schedule["soc_end_mwh"].between(-1e-7, config.capacity_mwh + 1e-7).all()
    assert abs(schedule.iloc[-1]["soc_end_mwh"] - config.final_soc_mwh) < 1e-7


def test_battery_never_charges_and_discharges_simultaneously() -> None:
    prices = np.array([-500.0] * 24)
    schedule = optimize_day(prices)
    simultaneous = (schedule["charge_mwh"] > 1e-7) & (schedule["discharge_mwh"] > 1e-7)
    assert not simultaneous.any()


def test_flat_prices_with_degradation_produce_no_dispatch() -> None:
    schedule = optimize_day(np.full(24, 50.0))
    assert schedule["charge_mwh"].sum() < 1e-7
    assert schedule["discharge_mwh"].sum() < 1e-7
