from __future__ import annotations

import numpy as np
import pandas as pd


def error_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    mask = actual.notna() & predicted.notna()
    error = predicted.loc[mask] - actual.loc[mask]
    return {
        "n": int(mask.sum()),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(error.mean()),
    }


def _daily_rank_correlation(frame: pd.DataFrame, prediction: str) -> float:
    correlations = frame.groupby("delivery_date", observed=True).apply(
        lambda group: group["price_eur_mwh"].corr(group[prediction], method="spearman"),
        include_groups=False,
    )
    return float(correlations.mean())


def evaluate_models(
    frame: pd.DataFrame,
    models: list[str] | tuple[str, ...],
    period_name: str,
) -> pd.DataFrame:
    baseline_mae = error_metrics(frame["price_eur_mwh"], frame["previous_day"])["mae"]
    rows: list[dict] = []
    for model in models:
        metrics = error_metrics(frame["price_eur_mwh"], frame[model])
        rows.append(
            {
                "period": period_name,
                "model": model,
                **metrics,
                "mae_skill_vs_previous_day": (
                    1.0 - metrics["mae"] / baseline_mae if baseline_mae else np.nan
                ),
                "mean_daily_spearman": _daily_rank_correlation(frame, model),
            }
        )
    return pd.DataFrame(rows)
