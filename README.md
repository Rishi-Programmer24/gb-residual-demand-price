# Wind, demand and GB day-ahead power prices

How much does a wind forecast help if you already know yesterday’s electricity
prices, recent demand and the time of day?

I tested this by training the same gradient boosting model twice, once with
the wind forecast and once without it. **Adding wind cut the mean absolute
error from £16.17/MWh to £11.61/MWh** across 12,815 hours of GB day-ahead prices.

The [Streamlit app](app/main.py) lets you explore both sides of that result.
Start with **Merit-order view** to see how prices changed with demand and wind.
Then open **Price forecast model** and pick a week to see where the model
missed the peaks or predicted a negative price.

## Run the dashboard

The data and model predictions are included. You can open the dashboard
without an API key, a data refresh or a training run. I used Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

## Why look at demand as well as wind?

A windy hour on a quiet Sunday and a windy hour during the Monday evening
peak can have very different prices. What matters for the rest of the
generating fleet is how much demand is left to meet.

Here I measure **residual demand** as national demand minus metered wind
generation. Across 17,472 hours from 22 July 2024 to 19 July 2026, prices
averaged **£31.40/MWh** in the lowest tenth of residual demand and
**£123.52/MWh** in the highest tenth.

Even when I compared hours on the same day, each extra GW of residual demand
was associated with a **£3.13/MWh** higher price. That comparison removes
factors that stay constant over the day. Outages and cross-border flows can
still change from hour to hour, so the estimate alone can't tell us what
caused the price to move.

<details>
<summary>Regression estimates and uncertainty</summary>

Figures computed **22 July 2026** from [the hourly sample](data/merged_clean.csv).
I used **728 delivery-date clusters** to allow for correlated errors within a day.

| Model | Estimated price change | Uncertainty | Fit |
|---|---|---|---|
| Residual demand, all hours | **+£3.46/MWh per additional GW** | day-clustered SE **£0.14**, 95% CI **£3.18 to £3.74** | R² **0.464** |
| Residual demand, same-day comparisons | **+£3.13/MWh per additional GW** | day-clustered SE **£0.11**, 95% CI **£2.92 to £3.35** | within R² **0.339** |
| Wind alone | **-£2.93/MWh per additional GW** | day-clustered SE **£0.21**, 95% CI **-£3.34 to -£2.52** | R² **0.134** |

The same-day model subtracts each day's mean from both price and residual
demand. Its within R² measures the share of the remaining price variation
that residual demand explains.

</details>

## Forecasting tomorrow’s prices

The regressions above use actual wind and demand. Those readings arrive too
late for a day-ahead forecast. For each delivery day I set the cutoff at
[09:50 London time](https://support.nordpoolgroup.com/support/solutions/articles/8000088463-about-the-n2ex-day-ahead-auction)
on the previous day and used four inputs.

- The latest Elexon wind forecast available by the cutoff
- Prices for the same local hour one day and one week earlier
- Demand for that hour two days earlier, since yesterday’s readings were still incomplete
- Hour of day, weekday and month

**One timing assumption matters here.** I checked publication times for wind
and both half-hourly demand readings. The historical price file has one update
time for the whole dataset. I assumed earlier prices were available after
their auctions, including the prices used to train each model.

I started training with data from 29 July 2024, refit the models at the start
of each month and updated the inputs daily. Each model forecast the same
12,815 hours from 1 February 2025 to 19 July 2026.

| Model | MAE (£/MWh) | RMSE (£/MWh) | Out-of-sample R² |
|---|---:|---:|---:|
| Yesterday, same hour | 16.71 | 26.88 | 0.246 |
| Last week, same hour | 21.24 | 32.00 | -0.069 |
| Linear regression | 15.34 | 20.03 | 0.581 |
| Hour-of-week fixed effects | 15.34 | 19.71 | 0.594 |
| **Gradient boosting** | **11.61** | **16.90** | **0.702** |

Gradient boosting beat yesterday’s price in **16 of 18 test months** and
reduced mean absolute error by **£5.10/MWh** overall. Removing wind from
the model raised the error by £4.56 (95% CI £3.75 to £5.32). I estimated
that interval by resampling whole delivery days 2,000 times.

### Where the forecasts struggled

**Price ranges were too narrow.** I trained models for the 10th, 50th and
90th percentiles. The middle 80% range averaged £33.33/MWh wide, but only
**73.9%** of actual prices fell inside it. In March 2026 that fell to 46%.
Try that month in the week picker to see the misses.

**Negative prices were rare.** The full sample includes **291 negative-price hours**
(**1.67%**), with a low of **-£41.08/MWh**. I kept all of them. Of the 219
negative hours in the test period, logistic regression caught 80% at a 10%
probability threshold. Only 26% of its alerts were correct. It still beat
gradient boosting on average precision, **0.556** versus **0.383**.

<details>
<summary>How accurate was the wind forecast itself?</summary>

I compared each forecast with metered wind generation for the same hour.

- MAE: **1.64 GW**
- RMSE: **2.15 GW**
- Mean error, actual minus forecast: **-1.32 GW**
- Forecasts issued after the gate cutoff: **0**

The forecasts ran high on average. Elexon’s forecast and metered series may
cover different wind farms, which could explain part of the gap.

Actual wind exceeded the forecast by more than 2 GW in **282 hours**, or
**1.6%** of the sample. Day-ahead prices averaged **£0.60/MWh lower** in
those hours. The 95% bootstrap interval ran from **-£3.10 to +£1.89/MWh**,
so the direction of the difference is uncertain. The auction had already
cleared by the time anyone could observe those errors.

</details>

## Data and timing

The target is [LCCC’s hourly GB reference price (IMRP)](https://dp.lowcarboncontracts.uk/dataset/imrp-actuals),
a weighted average of EPEX and Nord Pool day-ahead indices.
[Elexon](https://bmrs.elexon.co.uk/api-documentation) supplies the wind
forecast (`WINDFOR`), metered wind (`FUELHH`) and national demand (`INDO`).
[Embedded generation](https://www.neso.energy/data-portal/historic-demand-data/historic_demand_data_2026)
already reduces the demand visible on the transmission system. I subtract
only metered wind when calculating residual demand.

I join records by UTC delivery time and match historical hours by local
clock time. A market day starts at 23:00 London time on the preceding date.
On clock-change days the model averages the repeated 01:00 readings when
building lags, or uses 00:00 if 01:00 is missing. It keeps every delivery
hour distinct when scoring predictions.

## Reproduce the results

Run these commands from the project root with the virtual environment active.

```bash
python -m src.ml                    # Refit models and save predictions
python -m src.export_outputs        # Check the sample figures and rebuild charts
python -m unittest discover -s tests -v
```

The [model scores](outputs/ml/metrics.json), [hourly predictions](outputs/ml/predictions.csv)
and [interactive charts](outputs/charts/) are already in the repository.
The [forecast notes](docs/forecast-plan.md) cover the model settings and
validation checks.

<details>
<summary>Refresh the sample or use timestamped price releases</summary>

`python -m src.pipeline` replaces the local analysis CSV. To request a
specific period, use `python -m src.pipeline --start 2025-01-01 --end 2025-12-31`.
For recent [Nord Pool auction prices](https://data.nordpoolgroup.com/auction/n2ex/prices),
add `--price-source n2ex`. Older dates may be unavailable. The saved scores
and reproducibility checks refer to the original IMRP sample.

The model uses a separate [demand archive](data/indo_releases.csv.gz) with
the start time, publication time and demand for each half-hour. If you change
the training period, make sure the archive covers it and adjust the dates
in [src/ml.py](src/ml.py).

To check price availability at each forecast and refit, supply a CSV with
`delivery_start_utc,published_at_utc,price_gbp_mwh`. Include one row per
hourly release or revision and use ISO timestamps with UTC offsets.

```bash
python -m src.ml --price-releases data/raw/imrp_releases.csv --output outputs/ml_asof
```

This mode stops if a required lag is unavailable, excludes unpublished
training labels and uses final prices for scoring. The tests use synthetic
revisions. The dashboard reads the original `outputs/ml` directory.

</details>
