from __future__ import annotations

import numpy as np
import pandas as pd

from power_value.features import build_features, delivery_day_counts


def _sample_frame(periods: int = 500) -> pd.DataFrame:
    index = pd.date_range("2023-01-01", periods=periods, freq="h", tz="UTC")
    values = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "price_eur_mwh": values,
            "forecast_load_mwh": 50_000 + values,
            "forecast_wind_offshore_mwh": 2_000 + 0 * values,
            "forecast_wind_onshore_mwh": 10_000 + 0 * values,
            "forecast_solar_mwh": 1_000 + 0 * values,
        },
        index=index,
    )


def test_price_features_are_closed_at_previous_day() -> None:
    raw = _sample_frame()
    featured = build_features(raw)
    assert featured.iloc[200]["price_lag_24h"] == raw.iloc[176]["price_eur_mwh"]
    original = featured.iloc[200][["price_lag_24h", "price_rolling_mean_7d"]].copy()
    raw.loc[raw.index[200] :, "price_eur_mwh"] = 1_000_000
    changed = build_features(raw)
    pd.testing.assert_series_equal(
        original,
        changed.iloc[200][["price_lag_24h", "price_rolling_mean_7d"]],
    )


def test_dst_days_preserve_23_and_25_hours() -> None:
    index = pd.date_range("2024-01-01", "2025-01-01", inclusive="left", freq="h", tz="UTC")
    raw = pd.DataFrame({"price_eur_mwh": np.ones(len(index))}, index=index)
    counts = delivery_day_counts(build_features(raw))
    assert counts.loc[pd.Timestamp("2024-03-31").date()] == 23
    assert counts.loc[pd.Timestamp("2024-10-27").date()] == 25
