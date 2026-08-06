from __future__ import annotations

import calendar
from datetime import date, timedelta
from math import pi

import numpy as np
import pandas as pd

from .config import LOCAL_TIMEZONE


def _easter_sunday(year: int) -> date:
    """Gregorian Easter date using the Anonymous Gregorian algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def german_national_holidays(year: int) -> set[date]:
    easter = _easter_sunday(year)
    return {
        date(year, 1, 1),
        easter - timedelta(days=2),
        easter + timedelta(days=1),
        date(year, 5, 1),
        easter + timedelta(days=39),
        easter + timedelta(days=50),
        date(year, 10, 3),
        date(year, 12, 25),
        date(year, 12, 26),
    }


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.index.tz is None:
        raise ValueError("Input index must be timezone-aware UTC timestamps")
    frame = raw.copy().sort_index()
    local = frame.index.tz_convert(LOCAL_TIMEZONE)
    frame["delivery_date"] = pd.Index(local.date)
    frame["hour_local"] = local.hour
    frame["utc_offset_hours"] = [value.utcoffset().total_seconds() / 3600 for value in local]
    frame["day_of_week"] = local.dayofweek
    frame["month"] = local.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)

    years = sorted(set(local.year))
    holidays = set().union(*(german_national_holidays(year) for year in years))
    frame["is_public_holiday"] = [int(value in holidays) for value in frame["delivery_date"]]

    frame["hour_sin"] = np.sin(2 * pi * frame["hour_local"] / 24)
    frame["hour_cos"] = np.cos(2 * pi * frame["hour_local"] / 24)
    frame["dow_sin"] = np.sin(2 * pi * frame["day_of_week"] / 7)
    frame["dow_cos"] = np.cos(2 * pi * frame["day_of_week"] / 7)
    frame["month_sin"] = np.sin(2 * pi * (frame["month"] - 1) / 12)
    frame["month_cos"] = np.cos(2 * pi * (frame["month"] - 1) / 12)

    # Day-ahead prices for the entire previous delivery day are known before
    # the 11:45 D-1 forecast cutoff. Every rolling feature is closed at t-24h.
    known_price = frame["price_eur_mwh"].shift(24)
    frame["price_lag_24h"] = known_price
    frame["price_lag_168h"] = frame["price_eur_mwh"].shift(168)
    frame["price_rolling_mean_7d"] = known_price.rolling(168, min_periods=72).mean()
    frame["price_rolling_std_7d"] = known_price.rolling(168, min_periods=72).std()

    return frame


def delivery_day_counts(frame: pd.DataFrame) -> pd.Series:
    return frame.groupby("delivery_date", observed=True).size()


def expected_hours_in_year(year: int) -> int:
    return (366 if calendar.isleap(year) else 365) * 24
