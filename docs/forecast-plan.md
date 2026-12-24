# Forecasting the GB day-ahead reference price

Can a gradient-boosted model predict hourly GB IMRP more accurately than yesterday's price, linear regression and hour-of-week fixed effects? Measure success by mean absolute error (MAE) in £/MWh on the same unseen hours. Report the result even if a baseline wins.

Use 09:50 Europe/London on D−1 as the information cutoff for market delivery day D, following the existing wind analysis. IMRP combines EPEX and Nord Pool prices. This exercise does not forecast the exact N2EX clearing price or measure trading profits.

## 1. Establish what was available

The saved simulation is **retrospective with assumed IMRP availability**. The pipeline also supports timestamped price releases via `--price-releases`. For a fully point-in-time claim, verify the publication history of inputs and training labels first.

| Input | Rule | Evidence and remaining work |
|---|---|---|
| Wind | Use the latest WINDFOR issued by the cutoff for each UTC interval. | Check nonmissing publication and cutoff times against the independently calculated gate. |
| Price | Same local hour on market days D−1 and D−7. | All 17,472 rows have the same July 2026 update timestamp. Prior auctions having cleared does not prove the stored IMRP values were available. Obtain dated releases or reconstruct from contemporaneous inputs with verified weights and timestamps. |
| Demand | Same local hour on D−2. D−1 is incomplete at the cutoff. | The ML pipeline uses a separate Elexon INDO archive. It selects each half-hour’s latest publication by the prediction cutoff, then averages both readings. |
| Calendar | Local delivery hour, weekday and month. | Derive from UTC in Europe/London. The first hour of a product day is 23:00 on the previous local date. |

For a verified run, store source intervals, publication times and cutoff with each feature. Exclude unverified inputs and restrict training to labels released by the refit time. If historical label releases cannot be established, retain the retrospective label. Final IMRP can still be used for scoring. Keep actual wind, current demand, realised residual demand and forecast error out of the feature set.

Keep one row per UTC interval. Join lags by market date and local clock hour. Average the two source readings for a repeated autumn hour. Keep both autumn target hours distinct. For a missing spring 01:00 source hour use that source day's 00:00 and flag the substitution. Reject unexpected gaps and duplicate UTC keys.

## 2. Run a daily forecast with monthly refits

- Use 22–28 July 2024 for lag history. Begin fitting with 29 July 2024 through 31 January 2025, subject to label availability.
- Refit at the first forecast cutoff of each month on expanding history. Freeze parameters for the month. Refresh inputs at each daily cutoff. Earlier test days may supply later lags once available.
- Score 1 February 2025 through 19 July 2026, including the partial final month. Expect 18 folds and 12,815 predictions per model on this snapshot. Fit all transformations within each training fold. Disable automatic random validation in boosting and fix seeds and hyperparameters before evaluation.
- Report pooled hourly MAE and RMSE, monthly errors and months won against yesterday. Include counts and dates. Avoid averaging monthly scores to estimate pooled error.

| Model | Specification |
|---|---|
| Persistence | Yesterday's same-hour price. Also report last week's same-hour price. |
| Linear | OLS with wind forecast, lagged demand, both lagged prices, sine/cosine of hour, weekday and month indicators. |
| Fixed effects | Replace hour and weekday terms with local hour-of-week indicators, retaining the other OLS inputs. The existing delivery-date effects are unknown for a new day. |
| Gradient boosting | HistGradientBoostingRegressor with squared error and the linear model's inputs. Start with 100 iterations, 15 leaves and learning rate 0.05. |

Do not add demand minus wind alongside both components in OLS. It is an exact linear combination. For a direct link to the wind study, rerun boosting without wind on identical folds and report the change in MAE. This measures incremental predictive value, not causality.

### Snapshot checks

Using the lag rules above and assuming availability, yesterday scored **£16.71/MWh MAE** and **£26.88/MWh RMSE**. Last week scored **£21.24/MWh MAE** and **£32.00/MWh RMSE**. Reproduce these before interpreting model results. Recompute when data or availability rules change.

## 3. Add uncertainty and negative-price risk

Fit three quantile boosting models on the same folds for P10, P50 and P90. Record the raw crossing rate before sorting each triplet. Score the ordered forecasts with pinball loss per quantile, empirical P10–P90 coverage against 80% nominal and mean width in £/MWh. Check coverage by month. Use P50 as the median line in the band chart and distinguish it from the squared-error forecast.

For IMRP below £0/MWh, compare logistic regression and histogram gradient boosting. Standardise continuous logistic inputs within each training fold. Report pooled average precision with the test prevalence as reference, a precision–recall curve and Brier score versus a constant training-fold prevalence forecast. Show precision, recall and alert count at a predeclared illustrative 10% probability threshold. Never tune it on test outcomes.

There are **219 negative hours out of 12,815 (1.71%)**. Six test months have no negative hours. Show event counts, false alerts and Brier scores for those months. Mark monthly average precision and recall unavailable where there are no positives. Mark precision unavailable when there are no alerts.

## 4. Deliver and verify

1. Pin a compatible scikit-learn release in requirements.txt and use a project virtual environment. Implement feature construction, folds, fitting and scoring in src/ml.py. Run offline with `python -m src.ml`.
2. Write outputs/ml/predictions.csv and metrics.json with UTC keys, cutoffs, fold IDs, actuals, forecasts, probabilities, aggregate and monthly scores, timing assumptions, model settings and source CSV hash.
3. Add a Streamlit Forecast tab reading saved outputs. Show the target, timing caveat, evaluation dates, comparison table, wind ablation, selectable week with actuals and prediction band, interval diagnostics and negative-price metrics. Label full-test metrics separately from the selected week. Warn on stale or missing outputs.
4. Test the four clock changes, gate conversions, fold boundaries, lag provenance, unique keys, expected counts, ordered quantiles, valid probabilities and zero-event months. Change future prices and outturns and confirm earlier predictions stay unchanged. Verify a late revision cannot alter a verified historical feature.
5. Run the existing tests and add measured results and limitations to README.md and docs/walkthrough.md. Defer SHAP, trading simulation and tuning.

## CV wording supported by the saved run

- Built a Python pipeline to forecast GB day-ahead prices using point-in-time wind forecasts and lagged demand, historical prices and calendar features. Walk-forward validation over 18 folds gave gradient boosting £11.61/MWh MAE versus £15.34 for both linear and hour-of-week fixed-effects models.
- Integrated P10/P50/P90 forecasts and a negative-price classifier into an interactive Streamlit dashboard with interval coverage and precision–recall diagnostics.

In discussion, distinguish the timestamped wind and demand inputs from the assumed availability of historical IMRP. The strict price replay has been tested with synthetic revisions.
