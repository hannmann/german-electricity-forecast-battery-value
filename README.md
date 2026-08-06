# Forecast Accuracy and Battery Value in the German Day-Ahead Market

**Question:** Does a more accurate day-ahead electricity-price forecast necessarily lead to a
more valuable battery schedule?

This project compares out-of-sample price forecasts for the Germany-Luxembourg day-ahead market
and uses each forecast to schedule the same simplified 1 MW / 2 MWh battery. Forecasts are
evaluated by both mean absolute error (MAE) and simulated net day-ahead revenue.

## Approach

- **Data:** Hourly day-ahead prices and load forecasts from
  [Bundesnetzagentur | SMARD.de](https://www.smard.de/en), 2021-2024.
- **Decision time:** 11:45 Europe/Berlin on D-1, before the 12:00 day-ahead gate closure.
- **Validation:** Initial training on 2021-2022, model selection on expanding 2023 forecasts,
  and one final evaluation on the 2024 test year.
- **Forecasts:** Previous-day persistence, previous-week persistence, a historical price profile,
  ridge regression, and histogram gradient boosting.
- **Battery:** 1 MW power, 2 MWh capacity, 90% round-trip efficiency, fixed daily start/end state
  of charge, and a simplified EUR 2.50/MWh throughput cost.
- **Dispatch:** A mixed-integer linear program enforces state-of-charge, efficiency, power, and
  mutually exclusive charging and discharging.

The detailed assumptions are documented in [the methodology](docs/methodology.md).

## Result

| 2024 strategy | Price MAE (EUR/MWh) | Simulated net battery revenue (EUR) |
|---|---:|---:|
| Previous day | 27.82 | 56,446 |
| Gradient boosting | **22.72** | 61,850 |
| Historical profile | 38.83 | **61,898** |
| Perfect foresight | n/a | 71,331 |

Gradient boosting improved both accuracy and simulated revenue relative to previous-day
persistence. The more interesting result is that the much less accurate historical-profile
forecast produced slightly higher battery revenue than gradient boosting.

The difference in revenue between those two strategies is small, so it is not evidence that the
historical profile is generally superior. It illustrates the central point of the project:
**average forecast accuracy and operational value are related, but not necessarily aligned.** For
battery scheduling, the ordering of low- and high-price hours and the spreads between them can
matter more than average absolute error.

![Forecast accuracy versus simulated battery value](reports/forecast_value_relationship.png)

The underlying values are in [the result table](reports/result_summary.csv).

## Limitations

This is a simplified comparison of forecasting strategies, not an investment valuation. It:

- covers day-ahead arbitrage only, excluding intraday and balancing markets;
- excludes market-access costs, grid charges, taxes, capex, downtime, and imbalance exposure;
- assumes that the battery is a price taker and follows its daily schedule exactly;
- fixes the state of charge at the beginning and end of every delivery day, excluding cross-day
  arbitrage;
- uses a historical SMARD load-forecast series that may contain later revisions.

## Reproduce

The repository includes the processed SMARD snapshot used for the published result. Package
versions are pinned in `pyproject.toml`, and all stochastic components use fixed seeds.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
make reproduce
```

`make reproduce` runs the tests, rebuilds the result table, and regenerates the central figure
from the committed snapshot. `make refresh-data` explicitly replaces the snapshot with the latest
download from SMARD; because historical series may be revised, refreshing can change the results.

## Repository structure

```text
data/snapshot/                 fixed processed input used for the published result
docs/methodology.md            detailed assumptions and model design
reports/result_summary.csv     selected numerical result
reports/forecast_value_relationship.png
src/power_value/               data, forecasting, evaluation, and optimization code
scripts/                       data refresh and reproduction entry points
tests/                         leakage, time, and physical battery checks
```

Data source: Bundesnetzagentur | SMARD.de, licensed under
[CC BY 4.0](https://www.smard.de/en/datennutzung).
