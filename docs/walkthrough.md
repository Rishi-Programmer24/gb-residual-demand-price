# Two-minute walkthrough

**0:00-0:15 | Goal**

"This dashboard looks at how GB day-ahead power prices move with wind and
residual demand. The full pipeline uses public data and no API key."

**0:15-0:35 | Data discipline**

"The long-history price is LCCC's open GB day-ahead reference, weighted from
EPEX and Nord Pool indices; the pipeline also has an exact recent N2EX mode.
Wind forecasts, wind outturn and national demand come from Elexon. I keep only
the latest forecast available before the 09:50 N2EX gate and join every series
on the UTC interval start. That avoids look-ahead bias and handles the GB clock
change."

**0:35-1:05 | Relationship view**

"The headline model regresses price on residual demand, which is national
demand minus metered wind. Each extra GW is associated with £3.46/MWh higher
prices in pooled OLS. The day fixed-effects estimate is £3.13, with a
day-clustered 95% interval from £2.92 to £3.35. It compares hours within the same
delivery date, so daily gas, carbon and other date-level factors are held
constant. Its 0.339 R² is the within R², not an overall R² inflated by the day
dummies. The standard errors use 728 delivery-date clusters."

Show the binned merit-order curve. Point out that the mean rises from £31.40/MWh
in the lowest residual-demand bin to £123.52/MWh in the highest. The 291
negative-price hours are retained, not clipped.

**1:05-1:30 | Forecast-error view**

Show MAE, RMSE and mean bias, then open the error histogram. Mention that no
forecast selected by the pipeline was published after the gate. Keep the 2 GW
price comparison secondary because its confidence interval spans zero.

**1:30-1:50 | Commercial interpretation**

"The day effects control for anything constant within the date, including the
daily level of fuel costs. Hourly outages and interconnector flows are still
omitted, so this remains a merit-order association rather than a causal model.
An intraday test would also need timestamped forecast revisions and executable
prices."

**1:50-2:00 | Close**

"The project shows a reproducible public-data pipeline, point-in-time feature
discipline, day-clustered inference and a market specification that improves
when residual demand replaces wind alone."

**Optional 30 seconds | Price forecast model**

Open the Price forecast model tab. "Using only gate-time wind forecasts,
lagged prices and demand, and the calendar, gradient boosting cuts MAE from
£16.71 for yesterday's price to £11.61/MWh over 18 walk-forward folds. Removing
the wind forecast costs £4.56 of MAE, so wind carries real predictive value.
The 80% band only covers 73.9% of hours, and logistic regression beats boosting
on negative prices. I report both as measured. I verified wind and demand timestamps.
The pipeline can replay dated price revisions, but the historical IMRP file
only has a file update time. These scores assume earlier prices were available."
