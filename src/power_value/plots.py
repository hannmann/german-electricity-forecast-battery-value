from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "previous_day": "#9CA3AF",
    "historical_profile": "#F59E0B",
    "gradient_boosting": "#059669",
}


def forecast_value_relationship(
    result_summary: pd.DataFrame,
    path: Path,
) -> None:
    selected = result_summary.dropna(subset=["price_mae_eur_mwh"]).copy()

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "font.size": 9,
        }
    )
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    for row in selected.itertuples():
        axis.scatter(
            row.price_mae_eur_mwh,
            row.net_battery_revenue_eur,
            s=55,
            color=COLORS.get(row.strategy, "#2563EB"),
        )
        axis.annotate(
            row.strategy.replace("_", " "),
            (row.price_mae_eur_mwh, row.net_battery_revenue_eur),
            xytext=(5, 4),
            textcoords="offset points",
        )
    axis.set_title("Forecast accuracy and simulated battery value")
    axis.set_xlabel("2024 MAE (EUR/MWh; lower is better)")
    axis.set_ylabel("2024 net battery revenue (EUR; higher is better)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
