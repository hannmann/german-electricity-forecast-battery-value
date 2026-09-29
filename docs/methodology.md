# Methodology

## Forecast origin and target

For delivery day D, the forecast is assumed to be issued at 11:45 Europe/Berlin on D-1. The
target is the vector of DE-LU hourly day-ahead clearing prices for D. All timestamps are stored in
UTC; local time is used only to construct delivery-hour and calendar features. This preserves the
23-hour spring and 25-hour autumn delivery days.

The main feature set contains:

- Day-ahead forecast system load.
- Day-ahead prices lagged by 24 and 168 elapsed hours.
- A seven-day rolling price mean and standard deviation, closed at target minus 24 hours.
- Cyclical local hour, weekday, and month variables.
- Weekend and German nationwide public-holiday indicators.

Wind and solar forecasts are not included because SMARD only guarantees their publication by
18:00 D-1. Downloaded histories do not establish that a pre-12:00 vintage was available. Actual
system variables are also excluded.

## Backtest

The initial estimation sample is 2021-2022. Models are refitted at the beginning of every month
on all observations strictly preceding that month. Predictions for 2023 form the validation set.
The choice between ridge and gradient boosting is fixed using 2023 MAE, after which 2024 is treated
as a locked test year. Hyperparameters are fixed in source code and are not tuned against 2024.

Metrics include MAE, RMSE, bias, mean daily Spearman rank correlation, hour-level MAE, errors for
negative prices, errors above 200 EUR/MWh, and errors above the pre-2024 training 95th percentile.

## Battery model

For each hour t, charge `c[t]` and discharge `d[t]` are grid-side MWh. State of charge follows

```text
soc[t+1] = soc[t] + eta * c[t] - d[t] / eta
eta = sqrt(0.90)
```

with `0 <= soc <= 2 MWh` and `0 <= c,d <= 1 MWh` per hourly interval. A binary variable `z[t]`
enforces

```text
c[t] <= 1 MW * z[t]
d[t] <= 1 MW * (1 - z[t])
```

so the optimizer cannot create artificial negative-price profit through simultaneous charging and
discharging. Each daily problem starts and ends at 1 MWh. The predicted price vector determines
the schedule; actual day-ahead prices determine realized revenue.

```text
gross revenue = sum(actual_price[t] * (d[t] - c[t]))
net revenue   = gross revenue - 2.50 EUR/MWh * sum(c[t] + d[t])
```

Perfect foresight solves the same problem using actual prices. Value capture is aggregate strategy
net revenue divided by aggregate perfect-foresight net revenue; daily ratios are not averaged.

## Uncertainty of revenue differences

Revenue differences between strategies are reported with a paired daily bootstrap. For each
pair of strategies, the 366 daily net-revenue differences in 2024 are resampled with replacement
5,000 times (fixed seed), and the 2.5th and 97.5th percentiles of the resampled totals form the
95% interval. Pairing by day removes the common day-to-day variation in achievable arbitrage, so
the interval reflects only how consistently one strategy outperforms the other. Days are treated
as independent; serial correlation in forecast quality would widen the intervals somewhat.

## Interpretation boundary

The revenue comparison isolates the operational consequence of using different point forecasts
for the same simplified battery. It does not estimate investment returns or generalize the 2024
result to future market regimes.
