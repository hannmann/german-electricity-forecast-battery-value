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


def paired_daily_bootstrap(
    daily_a: pd.Series,
    daily_b: pd.Series,
    n_resamples: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap the total difference between two strategies' daily outcomes.

    Days are resampled with replacement, keeping each day's pair together, so
    the interval shows how much the total depends on which days happened to
    fall in the test year.
    """
    aligned = pd.concat([daily_a, daily_b], axis=1, join="inner").dropna()
    difference = (aligned.iloc[:, 0] - aligned.iloc[:, 1]).to_numpy(dtype=float)
    if difference.size == 0:
        raise ValueError("No overlapping days to compare")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, difference.size, size=(n_resamples, difference.size))
    totals = difference[draws].sum(axis=1)
    lower, upper = np.percentile(totals, [2.5, 97.5])
    return {
        "n_days": int(difference.size),
        "total_difference_eur": float(difference.sum()),
        "ci95_lower_eur": float(lower),
        "ci95_upper_eur": float(upper),
        "share_of_days_first_higher": float((difference > 0).mean()),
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
