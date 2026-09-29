from __future__ import annotations

from pathlib import Path

import pandas as pd

from .battery import simulate_battery_strategies
from .config import PRIMARY_FEATURES, PROJECT_ROOT, BatteryConfig
from .evaluation import evaluate_models, paired_daily_bootstrap
from .features import build_features
from .forecasting import FORECAST_MODELS, BacktestConfig, expanding_monthly_backtest
from .plots import forecast_value_relationship
from .smard import load_processed

PUBLISHED_STRATEGIES = (*FORECAST_MODELS, "perfect_foresight")


def _result_summary(
    metrics: pd.DataFrame,
    battery_summary: pd.DataFrame,
    selected_model: str,
) -> pd.DataFrame:
    test_metrics = (
        metrics[metrics["period"] == "test_2024"]
        .set_index("model")
        .reindex(list(PUBLISHED_STRATEGIES))
    )
    battery = battery_summary.set_index("strategy").reindex(list(PUBLISHED_STRATEGIES))
    return pd.DataFrame(
        {
            "strategy": list(PUBLISHED_STRATEGIES),
            "price_mae_eur_mwh": test_metrics["mae"].to_numpy(dtype=float),
            "price_bias_eur_mwh": test_metrics["bias"].to_numpy(dtype=float),
            "mean_daily_spearman": test_metrics["mean_daily_spearman"].to_numpy(dtype=float),
            "net_battery_revenue_eur": battery["net_revenue_eur"].to_numpy(dtype=float),
            "share_of_perfect_foresight": battery["share_of_perfect_foresight"].to_numpy(
                dtype=float
            ),
            "selected_on_2023_validation": [
                strategy == selected_model for strategy in PUBLISHED_STRATEGIES
            ],
        }
    )


def _revenue_differences(schedules: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Compare the selected model's daily net revenue with every other strategy."""
    daily = schedules.pivot_table(
        index="delivery_date",
        columns="strategy",
        values="net_revenue_eur",
        aggfunc="sum",
    )
    rows: list[dict] = []
    for other in PUBLISHED_STRATEGIES:
        if other == reference:
            continue
        rows.append(
            {
                "strategy": reference,
                "compared_with": other,
                **paired_daily_bootstrap(daily[reference], daily[other]),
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
    selected_model = str(validation_models.sort_values("mae").iloc[0]["model"])

    schedules, battery_summary = simulate_battery_strategies(
        test,
        FORECAST_MODELS,
        BatteryConfig(),
    )
    result_summary = _result_summary(metrics, battery_summary, selected_model)
    revenue_differences = _revenue_differences(schedules, selected_model)

    reports.mkdir(parents=True, exist_ok=True)
    result_summary.to_csv(reports / "result_summary.csv", index=False)
    revenue_differences.to_csv(reports / "revenue_differences.csv", index=False)
    forecast_value_relationship(
        result_summary,
        reports / "forecast_value_relationship.png",
    )
    return result_summary
