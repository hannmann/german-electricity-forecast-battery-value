from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

COLORS = {
    "previous_day": "#A8B0BA",
    "previous_week": "#A8B0BA",
    "historical_profile": "#F59E0B",
    "ridge": "#A8B0BA",
    "gradient_boosting": "#059669",
}

LABELS = {
    "previous_day": "Previous day",
    "previous_week": "Previous week",
    "historical_profile": "Historical profile",
    "ridge": "Ridge",
    "gradient_boosting": "Gradient boosting",
}


def forecast_value_relationship(
    result_summary: pd.DataFrame,
    path: Path,
) -> None:
    selected = result_summary.dropna(subset=["price_mae_eur_mwh"]).copy()
    selected = selected.sort_values("price_mae_eur_mwh").reset_index(drop=True)
    oracle_revenue = float(
        result_summary.loc[
            result_summary["strategy"] == "perfect_foresight",
            "net_battery_revenue_eur",
        ].iloc[0]
    )
    y_positions = np.arange(len(selected))
    colors = [COLORS.get(strategy, "#A8B0BA") for strategy in selected["strategy"]]

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    fig, (mae_axis, rank_axis, revenue_axis) = plt.subplots(
        ncols=3,
        sharey=True,
        figsize=(12.0, 4.4),
        gridspec_kw={"width_ratios": [0.9, 0.9, 1.25], "wspace": 0.08},
        constrained_layout=True,
    )

    mae_values = selected["price_mae_eur_mwh"].to_numpy()
    rank_values = selected["mean_daily_spearman"].to_numpy()
    revenue_values = selected["net_battery_revenue_eur"].to_numpy()
    mae_axis.barh(y_positions, mae_values, color=colors, height=0.58)
    rank_low = np.floor((rank_values.min() - 0.03) * 20) / 20
    rank_axis.hlines(y_positions, rank_low, rank_values, color="#D1D5DB", linewidth=1.2)
    rank_axis.scatter(rank_values, y_positions, color=colors, s=90, zorder=3)
    revenue_axis.barh(y_positions, revenue_values, color=colors, height=0.58)

    mae_axis.set_yticks(
        y_positions,
        [LABELS.get(strategy, strategy.replace("_", " ")) for strategy in selected["strategy"]],
    )
    mae_axis.invert_yaxis()
    mae_axis.set_xlim(0, max(mae_values) * 1.22)
    rank_axis.set_xlim(rank_low, np.ceil((rank_values.max() + 0.04) * 20) / 20)
    revenue_axis.set_xlim(0, oracle_revenue * 1.08)

    for position, value in zip(y_positions, mae_values, strict=True):
        mae_axis.text(value + 0.45, position, f"{value:.1f}", va="center")
    for position, value in zip(y_positions, rank_values, strict=True):
        rank_axis.text(value + 0.012, position, f"{value:.3f}", va="center")
    for position, value in zip(y_positions, revenue_values, strict=True):
        revenue_axis.text(value + 900, position, f"€{value / 1000:.1f}k", va="center")

    revenue_axis.axvline(
        oracle_revenue,
        color="#374151",
        linestyle="--",
        linewidth=1.1,
    )
    revenue_axis.text(
        oracle_revenue - 900,
        -0.72,
        f"Perfect foresight  €{oracle_revenue / 1000:.1f}k",
        ha="right",
        va="center",
        color="#374151",
        fontsize=8.5,
    )

    for axis in (mae_axis, rank_axis, revenue_axis):
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
    rank_axis.tick_params(axis="y", labelleft=False)
    revenue_axis.tick_params(axis="y", labelleft=False)
    revenue_axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"€{value / 1000:.0f}k"))

    mae_axis.set_title("Price forecast error\nlower is better", loc="left", fontsize=11)
    rank_axis.set_title("Ranking of hours within a day\nhigher is better", loc="left", fontsize=11)
    revenue_axis.set_title("Simulated battery revenue\nhigher is better", loc="left", fontsize=11)
    mae_axis.set_xlabel("2024 MAE (EUR/MWh)")
    rank_axis.set_xlabel("2024 mean daily Spearman correlation")
    revenue_axis.set_xlabel("2024 net revenue")
    fig.suptitle("Forecast accuracy and battery value by strategy", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
