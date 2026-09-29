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
- **Validation:** Initial training on 2021-2022, model selection by MAE on expanding 2023
  forecasts, and one final evaluation on the 2024 test year. The selected model is recorded in
  the result table rather than fixed in code.
- **Forecasts:** Previous-day persistence, previous-week persistence, a historical price profile,
  ridge regression, and histogram gradient boosting.
- **Battery:** 1 MW power, 2 MWh capacity, 90% round-trip efficiency, fixed daily start/end state
  of charge, and a simplified EUR 2.50/MWh throughput cost.
- **Dispatch:** A mixed-integer linear program enforces state-of-charge, efficiency, power, and
  mutually exclusive charging and discharging.

The detailed assumptions are documented in [the methodology](docs/methodology.md).

## Result

| 2024 strategy | Price MAE (EUR/MWh) | Bias (EUR/MWh) | Daily rank correlation | Net battery revenue (EUR) |
|---|---:|---:|---:|---:|
| Gradient boosting | **22.54** | +2.5 | **0.808** | 61,574 |
| Ridge | 25.39 | +0.7 | 0.786 | 60,815 |
| Previous day | 27.82 | −0.1 | 0.715 | 56,446 |
| Previous week | 32.80 | −1.5 | 0.758 | 58,703 |
| Historical profile | 38.83 | +31.8 | 0.797 | **61,898** |
| Perfect foresight | n/a | n/a | n/a | 71,331 |

Gradient boosting, the model selected on 2023 validation MAE, has the lowest 2024 MAE, yet the
historical profile earns practically the same battery revenue with an MAE roughly 70% higher.

**Why:** a battery's schedule depends on *which hours of a day are relatively cheap or
expensive*, not on the absolute price level. Most of the historical profile's error is a
constant upward bias of about 32 EUR/MWh, which shifts every hour of a day by a similar amount
and leaves the charging and discharging decisions largely unchanged. The mean daily Spearman rank
correlation between forecast and actual prices captures what the battery does care about, and
it orders the strategies' revenues almost exactly where MAE does not.

**How certain is the gap?** Resampling the 366 test days (paired bootstrap, 5,000 draws) gives:

| Gradient boosting vs. | Revenue difference (EUR) | 95% interval (EUR) |
|---|---:|---:|
| Previous day | +5,128 | +3,626 to +6,761 |
| Previous week | +2,871 | +1,670 to +4,192 |
| Ridge | +759 | −86 to +1,594 |
| Historical profile | −324 | −1,420 to +844 |

The better models clearly beat simple persistence, but the difference between gradient boosting
and the historical profile is indistinguishable from zero. The takeaway is not that one of them
is better, but that for storage dispatch, forecasts should be selected and tuned on metrics that
reflect the decision, such as rank correlation or realised value, rather than on MAE alone.

![Forecast accuracy, ranking quality and battery value by strategy](reports/forecast_value_relationship.png)

The underlying values are in [the result table](reports/result_summary.csv) and
[the bootstrap comparison](reports/revenue_differences.csv).

## Limitations

This is a simplified comparison of forecasting strategies, not an investment valuation. It:

- covers day-ahead arbitrage only, excluding intraday and balancing markets;
- excludes market-access costs, grid charges, taxes, capex, downtime, and imbalance exposure;
- assumes that the battery is a price taker and follows its daily schedule exactly;
- fixes the state of charge at the beginning and end of every delivery day, excluding cross-day
  arbitrage;
- uses a historical SMARD load-forecast series that may contain later revisions;
- uses hourly products. Since 1 October 2025, the day-ahead auction trades 15-minute products,
  which adds intra-hour price shape that a battery can exploit and a forecast must capture.

## Reproduce

The repository includes the processed SMARD snapshot used for the published result. Package
versions are pinned in `pyproject.toml`, and all stochastic components use fixed seeds.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
make reproduce
```

`make reproduce` runs the tests, rebuilds the result tables, and regenerates the central figure
from the committed snapshot. Gradient boosting is the only result sensitive to the scikit-learn
version: with scikit-learn 1.9.0 its 2024 MAE is 22.72 EUR/MWh and its revenue EUR 61,850, a
shift well inside the bootstrap intervals above. `make refresh-data` explicitly replaces the
snapshot with the latest download from SMARD; because historical series may be revised,
refreshing can change the results.

## Repository structure

```text
data/snapshot/                 fixed processed input used for the published result
docs/methodology.md            detailed assumptions and model design
reports/result_summary.csv     accuracy, ranking, and revenue by strategy
reports/revenue_differences.csv  bootstrap intervals for revenue differences
reports/forecast_value_relationship.png
src/power_value/               data, forecasting, evaluation, and optimization code
scripts/                       data refresh and reproduction entry points
tests/                         leakage, time, physical battery, and bootstrap checks
```

Data source: Bundesnetzagentur | SMARD.de, licensed under
[CC BY 4.0](https://www.smard.de/en/datennutzung).
