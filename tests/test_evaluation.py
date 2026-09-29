from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from power_value.evaluation import paired_daily_bootstrap


def _daily(values: np.ndarray) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D").date
    return pd.Series(values, index=index)


def test_constant_daily_gap_has_zero_width_interval() -> None:
    base = np.random.default_rng(1).normal(100.0, 30.0, size=60)
    result = paired_daily_bootstrap(_daily(base + 5.0), _daily(base))
    assert result["total_difference_eur"] == pytest.approx(300.0)
    assert result["ci95_lower_eur"] == pytest.approx(300.0)
    assert result["ci95_upper_eur"] == pytest.approx(300.0)
    assert result["share_of_days_first_higher"] == 1.0


def test_interval_contains_total_and_is_reproducible() -> None:
    rng = np.random.default_rng(2)
    a = _daily(rng.normal(0.0, 50.0, size=200))
    b = _daily(rng.normal(0.0, 50.0, size=200))
    first = paired_daily_bootstrap(a, b, seed=7)
    second = paired_daily_bootstrap(a, b, seed=7)
    assert first == second
    assert first["ci95_lower_eur"] <= first["total_difference_eur"] <= first["ci95_upper_eur"]


def test_only_overlapping_days_are_compared() -> None:
    a = _daily(np.ones(10))
    b = _daily(np.zeros(5))
    assert paired_daily_bootstrap(a, b)["n_days"] == 5
