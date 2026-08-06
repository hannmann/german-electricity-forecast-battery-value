from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BacktestConfig:
    first_prediction_month: str = "2023-01-01"
    end_prediction_month: str = "2025-01-01"
    minimum_training_rows: int = 24 * 365


def monthly_blocks(start: str, end: str) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    boundaries = pd.date_range(start, end, freq="MS", tz="Europe/Berlin")
    for block_start, block_end in pairwise(boundaries):
        yield block_start.tz_convert("UTC"), block_end.tz_convert("UTC")


def _ridge_model() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=20.0),
    )


def _tree_model() -> object:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=220,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=42,
        ),
    )


def _historical_profile(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    grouping = ["month", "is_weekend", "hour_local"]
    profile = train.groupby(grouping, observed=True)["price_eur_mwh"].median()
    fallback = train.groupby("hour_local", observed=True)["price_eur_mwh"].median()
    values: list[float] = []
    for row in test.itertuples():
        key = (row.month, row.is_weekend, row.hour_local)
        value = profile.get(key, np.nan)
        if pd.isna(value):
            value = fallback.get(row.hour_local, train["price_eur_mwh"].median())
        values.append(float(value))
    return np.asarray(values)


def expanding_monthly_backtest(
    frame: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    config: BacktestConfig | None = None,
) -> pd.DataFrame:
    """Generate strictly expanding, monthly-refitted out-of-sample forecasts."""
    config = config or BacktestConfig()
    output_blocks: list[pd.DataFrame] = []
    required = ["price_eur_mwh", *feature_columns]
    for block_start, block_end in monthly_blocks(
        config.first_prediction_month, config.end_prediction_month
    ):
        train = frame.loc[frame.index < block_start].dropna(subset=["price_eur_mwh"])
        test = frame.loc[(frame.index >= block_start) & (frame.index < block_end)].copy()
        if test.empty:
            continue
        if len(train) < config.minimum_training_rows:
            raise ValueError(f"Only {len(train)} training rows before {block_start}")

        model_train = train.dropna(subset=["price_eur_mwh"])
        ridge = _ridge_model()
        tree = _tree_model()
        ridge.fit(model_train[list(feature_columns)], model_train["price_eur_mwh"])
        tree.fit(model_train[list(feature_columns)], model_train["price_eur_mwh"])

        test["previous_day"] = test["price_lag_24h"]
        test["previous_week"] = test["price_lag_168h"]
        test["historical_profile"] = _historical_profile(model_train, test)
        test["ridge"] = ridge.predict(test[list(feature_columns)])
        test["gradient_boosting"] = tree.predict(test[list(feature_columns)])
        test["training_end_utc"] = block_start - pd.Timedelta(hours=1)
        output_blocks.append(test)

    if not output_blocks:
        raise ValueError("No prediction blocks were generated")
    result = pd.concat(output_blocks).sort_index()
    return result.dropna(subset=required)


FORECAST_MODELS: tuple[str, ...] = (
    "previous_day",
    "previous_week",
    "historical_profile",
    "ridge",
    "gradient_boosting",
)
