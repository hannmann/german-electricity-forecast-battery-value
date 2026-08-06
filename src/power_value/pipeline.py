from __future__ import annotations

from pathlib import Path

import pandas as pd

from .battery import simulate_battery_strategies
from .config import PRIMARY_FEATURES, PROJECT_ROOT, BatteryConfig
from .evaluation import evaluate_models
from .features import build_features
from .forecasting import FORECAST_MODELS, BacktestConfig, expanding_monthly_backtest
from .plots import forecast_value_relationship
from .smard import load_processed

PUBLISHED_STRATEGIES = (
    "previous_day",
    "gradient_boosting",
    "historical_profile",
    "perfect_foresight",
)


def _result_summary(
    metrics: pd.DataFrame,
    battery_summary: pd.DataFrame,
) -> pd.DataFrame:
    test_metrics = metrics[metrics["period"] == "test_2024"].set_index("model")
    battery = battery_summary.set_index("strategy")
    rows: list[dict] = []
    for strategy in PUBLISHED_STRATEGIES:
        rows.append(
            {
                "strategy": strategy,
                "price_mae_eur_mwh": (
                    float(test_metrics.loc[strategy, "mae"])
                    if strategy in test_metrics.index
                    else float("nan")
                ),
                "net_battery_revenue_eur": float(battery.loc[strategy, "net_revenue_eur"]),
                "share_of_perfect_foresight": float(
                    battery.loc[strategy, "share_of_perfect_foresight"]
                ),
            }
        )
    return pd.DataFrame(rows)


def run_pipeline(project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    snapshot = project_root / "data/snapshot/smard_hourly_2021_2024.csv.gz"
    reports = project_root / "reports"
    if not snapshot.exists():
        raise FileNotFoundError(
            f"Missing fixed data snapshot: {snapshot}. Run `make refresh-data` explicitly."
        )

    raw = load_processed(snapshot)
    features = build_features(raw)
    predictions = expanding_monthly_backtest(
        features,
        PRIMARY_FEATURES,
        BacktestConfig(first_prediction_month="2023-01-01", end_prediction_month="2025-01-01"),
    )

    validation = predictions[pd.to_datetime(predictions["delivery_date"]).dt.year == 2023]
    test = predictions[pd.to_datetime(predictions["delivery_date"]).dt.year == 2024]
    metrics = pd.concat(
        [
            evaluate_models(validation, FORECAST_MODELS, "validation_2023"),
            evaluate_models(test, FORECAST_MODELS, "test_2024"),
        ],
        ignore_index=True,
    )

    validation_models = metrics[
        (metrics["period"] == "validation_2023")
        & (metrics["model"].isin(["ridge", "gradient_boosting"]))
    ]
    best_model = str(validation_models.sort_values("mae").iloc[0]["model"])
    if best_model != "gradient_boosting":
        raise RuntimeError(
            "The published result expects gradient boosting to be selected on 2023 validation."
        )

    _, battery_summary = simulate_battery_strategies(
        test,
        FORECAST_MODELS,
        BatteryConfig(),
    )
    result_summary = _result_summary(metrics, battery_summary)

    reports.mkdir(parents=True, exist_ok=True)
    result_summary.to_csv(reports / "result_summary.csv", index=False)
    forecast_value_relationship(
        result_summary[result_summary["strategy"].isin(PUBLISHED_STRATEGIES[:3])],
        reports / "forecast_value_relationship.png",
    )
    return result_summary
