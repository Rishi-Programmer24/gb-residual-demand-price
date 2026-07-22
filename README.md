# GB Wind and Day-Ahead Price Analytics

A Streamlit dashboard for exploring how wind, demand and their interaction
relate to hourly GB day-ahead power prices. The pipeline is built entirely from
public sources and does not need an API key, account or `.env` file.

The main result uses residual demand, defined here as Elexon national demand
minus metered wind outturn. This is closer to the quantity the marginal thermal
plant must serve than wind alone.

## Main finding

The included sample covers 22 July 2024 to 19 July 2026 and contains 17,472
complete hourly observations. Figures computed **22 July 2026** from the
committed `data/merged_clean.csv` snapshot.

- Pooled residual-demand regression: **+£3.46/MWh per additional GW**,
  day-clustered SE **£0.14**, 95% CI **£3.18 to £3.74**, R² **0.464**.
- Day fixed-effects regression: **+£3.13/MWh per additional GW**,
  day-clustered SE **£0.11**, 95% CI **£2.92 to £3.35**, within R² **0.339**.
- Wind-only regression: **-£2.93/MWh per additional GW**,
  day-clustered SE **£0.21**, 95% CI **-£3.34 to -£2.52**, R² **0.134**.

The residual-demand specification explains substantially more hourly price
variation because it includes both sides of the system balance. The fixed-effects
model demeans price and residual demand within each market delivery date. Its
slope is identified from within-day variation, holding constant gas, carbon and
every other factor that does not change within that date. The two slopes are
close, which suggests that daily fuel-cost variation is not dominating the
pooled result.

Hourly power prices are serially correlated, so all reported regression standard
errors are clustered by market delivery date. This allows arbitrary correlation
among the hourly errors within each date. The estimates use **728 delivery-date
clusters**, a comfortable count for conventional cluster-robust inference. The
fixed-effects result is more credible than the pooled comparison, but it is not
a causal estimate because hourly outages, interconnector flows and other
conditions are still omitted.

The reported **0.339 is within R²**. It measures how much within-day price
variation is explained after removing each day's mean. It is not the much higher
overall R² that would credit the date dummies for explaining differences between
days.

The wind-only slope and pooled residual-demand slope are also close to equal and
opposite: **-£2.93** versus **+£3.46/MWh per GW**. If price depended only on
demand net of wind, the two coefficients would be exact opposites. The smaller
wind-only magnitude is consistent with demand variation being left in that
model's error term.

## Nonlinearity and negative prices

A single slope averages over a curved supply stack. The dashboard therefore
includes a binned scatter with ten equally sized residual-demand groups. Mean
price rises from **£31.40/MWh** in the lowest bin to **£123.52/MWh** in the
highest, with a visibly steeper tail at high residual demand.

The sample contains **291 negative-price hours**, or **1.67%** of all aligned
hours, with a minimum of **-£41.08/MWh**. These observations are kept exactly as
published. The pipeline does not drop, winsorise or clip negative prices.

## Forecast diagnostics

The wind forecast is selected point in time. For each product day, the pipeline
keeps the latest Elexon WINDFOR publication available before the 09:50 GB N2EX
auction gate. Later revisions are excluded.

In the included sample:

- MAE: **1.64 GW**
- RMSE: **2.15 GW**
- Mean error, actual minus forecast: **-1.32 GW**
- Positive errors above 2 GW: **282 hours**, or **1.6%** of the sample
- Forecast records selected after the gate cutoff: **0**

The negative mean error means the selected forecast was above FUELHH metered
outturn on average. INDO is measured at the transmission boundary, where
embedded wind and solar appear as lower demand rather than visible generation.
FUELHH removes the metered wind fleet from INDO, while WINDFOR and FUELHH may
not cover identical fleets. That coverage mismatch is a plausible contributor
to the bias, so the full -1.32 GW should not be treated as pure forecast-model
error.

The original 2 GW price comparison is kept as a secondary diagnostic. Those
hours averaged **£0.60/MWh lower** than other hours, with an unadjusted 95%
bootstrap interval of roughly **-£3.10 to +£1.89/MWh**. The interval spans zero.
More importantly, the day-ahead price is fixed before actual wind is known, so
this is not a backtest of an intraday strategy.

## Quick start

Python 3.11 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Refresh the two-year public-data sample
python -m src.pipeline

# Open the dashboard
streamlit run app/main.py
```

The committed `data/merged_clean.csv` lets the dashboard open immediately.
You can also request a different date range:

```bash
python -m src.pipeline --start 2025-01-01 --end 2025-12-31
```

For the exact recent Nord Pool N2EX curve instead of the longer GB IMRP series:

```bash
python -m src.pipeline --price-source n2ex \
  --start 2026-06-10 --end 2026-07-20
```

Nord Pool's unauthenticated Data Portal exposes a recent rolling window. Older
requests may return HTTP 401. The long-history default uses LCCC IMRP instead.
Elexon MID is not used as a fallback because it is a different, half-hourly
market-index product rather than a day-ahead auction price.

## Data and alignment

| Series | Public source | Resolution | Treatment |
|---|---|---:|---|
| Day-ahead price | LCCC IMRP actuals | Hourly | Weighted EPEX and Nord Pool GB day-ahead reference in GBP/MWh |
| Exact N2EX price, optional | Nord Pool public Data Portal | Hourly | Recent rolling window, used as published |
| Wind forecast | Elexon `WINDFOR` | Hourly | Latest publication available before the 09:50 N2EX gate |
| Wind outturn | Elexon `FUELHH`, fuel `WIND` | Half-hourly | Mean of the readings in each UTC hour |
| National demand | Elexon `INDO` | Half-hourly | Mean of the readings in each UTC hour |

Every series is joined on its real UTC delivery-interval start. The code does
not infer an hour by halving settlement-period numbers. This keeps the 23-hour
and 25-hour clock-change days unambiguous.

The labelled day-ahead product day begins with the 23:00-00:00 GB hour on the
preceding calendar date. The pipeline stores the market delivery date and local
calendar date separately.

### Why INDO rather than ITSDO

Elexon defines INDO as demand measured through operational transmission-system
metering, including transmission losses but excluding station transformer load,
pumped-storage demand and interconnector demand. ITSDO includes all three. This
project uses INDO because the target concept is the national generation
requirement before those additional transmission-system loads.

Most embedded generation is not visible in transmission-system operational
metering. Embedded wind and solar therefore suppress INDO, so the demand series
implicitly nets them off. The explicit FUELHH subtraction removes metered wind.
This is useful, but the result should be described precisely as INDO minus
metered wind rather than total consumer demand minus all wind.

## How daily fuel costs are controlled

The day fixed-effects model controls for the daily level of NBP gas, carbon and
all other date-level influences without requiring a gas-price series. It does
this by comparing hours only with other hours on the same market delivery date.

ICE historical NBP data is licensed. A free daily gas series is available from
the ONS, but it is the System Average Price from the on-the-day commodity market,
not the NBP day-ahead contract. The project does not substitute a different gas
product. A fuller model could still add licensed NBP and carbon data, especially
if their within-day variation were relevant.

## Dashboard sections

- Merit-order view: pooled and day fixed-effects estimates, clustered uncertainty,
  a residual-demand scatter, a decile-binned merit-order curve, negative-price
  checks and comparison with the wind-only model.
- Forecast diagnostics: MAE, RMSE, mean bias, error distribution and the
  secondary 2 GW comparison.
- Method and data: point-in-time audit, coverage checks and model limitations.

Run the automated checks with:

```bash
python -m unittest discover -s tests -v
```

## Saved outputs

Rebuild the tables and interactive charts from the committed CSV with:

```bash
python -m src.export_outputs
```

The command first checks every computed README figure against the CSV. It stops
if the snapshot is stale, then writes:

- `outputs/analysis_summary.json`, containing the full-precision statistics
- `outputs/reproducibility_check.txt`, containing the CSV SHA-256 and audit result
- `outputs/tables/`, containing model, forecast and residual-demand-decile tables
- `outputs/charts/`, containing five interactive HTML charts

`requirements.txt` pins the exact direct dependency versions used for the
22 July 2026 rebuild.

## Sources

- [Elexon Insights Developer Portal](https://developer.data.elexon.co.uk/)
  documents the public keyless APIs and preserves publication timestamps.
- [Elexon API documentation](https://bmrs.elexon.co.uk/api-documentation)
  describes `WINDFOR`, `FUELHH` and `INDO`.
- [Elexon demand outturn](https://bmrs.elexon.co.uk/demand-outturn)
  documents the difference between INDO and ITSDO.
- [NESO historic demand data](https://www.neso.energy/data-portal/historic-demand-data/historic_demand_data_2026)
  explains how embedded wind and solar suppress transmission-level demand.
- [LCCC IMRP actuals](https://dp.lowcarboncontracts.uk/dataset/imrp-actuals)
  is published under the Open Government Licence and provides the hourly GB
  day-ahead reference price.
- [Nord Pool N2EX day-ahead page](https://data.nordpoolgroup.com/auction/n2ex/prices)
  publishes the recent auction curve.
- [Nord Pool N2EX auction overview](https://support.nordpoolgroup.com/support/solutions/articles/8000088463-about-the-n2ex-day-ahead-auction)
  documents the 09:50 gate closure.
- [ONS System Average Price of gas](https://www.ons.gov.uk/economy/economicoutputandproductivity/output/datasets/systemaveragepricesapofgas/2026)
  is the free gas series considered but not used as an NBP substitute.

The Nord Pool public-page endpoint is not the same as its supported subscription
API. Availability and retention can change. Check each provider's current terms
before redistributing data or using it commercially.

## Repository layout

```text
app/main.py             Streamlit dashboard
data/merged_clean.csv   Two-year reproducible OGL sample
src/fetch_elexon.py     WINDFOR, FUELHH and INDO client
src/fetch_imrp.py       Long-history GB IMRP client
src/fetch_n2ex.py       Exact recent N2EX client
src/clean_data.py       Point-in-time selection and UTC alignment
src/analytics.py        Regression and forecast diagnostics
src/pipeline.py         Command-line pipeline
tests/                  Cleaning, analytics and clock-change tests
docs/walkthrough.md     Two-minute demo script
outputs/                Generated audit, tables and interactive charts
```
