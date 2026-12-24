"""Streamlit dashboard for the keyless GB wind and day-ahead dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (  # noqa: E402
    analyze_forecast_error_impact,
    merit_order_takeaway,
    run_price_residual_demand_day_fe_regression,
    run_price_residual_demand_regression,
    run_price_wind_regression,
    summarize_forecast_accuracy,
    takeaway,
)


DATA_PATH = PROJECT_ROOT / "data" / "merged_clean.csv"
MODEL_METRICS_PATH = PROJECT_ROOT / "outputs" / "ml" / "metrics.json"
MODEL_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "ml" / "predictions.csv"
TEAL = "#087F8C"
NAVY = "#19324D"
CORAL = "#E76F51"
GOLD = "#E9C46A"


st.set_page_config(
    page_title="GB Power × Wind",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px;}
    [data-testid="stMetric"] {background: white; border: 1px solid #dfe7e8;
      border-radius: 12px; padding: 16px 18px;}
    .eyebrow {letter-spacing: .12em; text-transform: uppercase; color: #087F8C;
      font-size: .78rem; font-weight: 700; margin-bottom: .35rem;}
    .takeaway {background: linear-gradient(120deg, #0b7285, #19324d); color: white;
      padding: 1.15rem 1.35rem; border-radius: 14px; font-size: 1.12rem;
      line-height: 1.55; margin: .7rem 0 1.2rem;}
    .fine-print {color: #5d6d72; font-size: .88rem; line-height: 1.5;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_model_outputs(
    metrics_path: Path, predictions_path: Path, mtime: float
) -> tuple[dict, pd.DataFrame]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(
        predictions_path,
        parse_dates=["delivery_start_utc", "gate_cutoff_utc", "refit_cutoff_utc"],
    )
    predictions["delivery_start_local"] = predictions["delivery_start_utc"].dt.tz_convert(
        "Europe/London"
    )
    predictions["market_delivery_date"] = pd.to_datetime(predictions["market_delivery_date"])
    return metrics, predictions


@st.cache_data
def source_hash(path: Path, mtime: float) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optional_number(value: float | None, pattern: str) -> str:
    return "n/a" if value is None or pd.isna(value) else pattern.format(value)


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        parse_dates=[
            "delivery_start_utc",
            "delivery_end_utc",
            "forecast_published_at_utc",
            "forecast_cutoff_utc",
        ],
    )
    frame["delivery_start_local"] = frame["delivery_start_utc"].dt.tz_convert(
        "Europe/London"
    )
    frame["market_delivery_date"] = pd.to_datetime(frame["market_delivery_date"])
    return frame.sort_values("delivery_start_utc").reset_index(drop=True)


def signed_money(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}£{abs(value):,.2f}"


def signed_number(value: float, suffix: str = "") -> str:
    return f"{value:+.2f}{suffix}"


def chart_layout(figure: go.Figure, height: int = 440) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font=dict(color=NAVY),
        hoverlabel=dict(bgcolor="white"),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    figure.update_xaxes(showgrid=False, linecolor="#dfe7e8")
    figure.update_yaxes(gridcolor="#edf1f2", zerolinecolor="#cbd7d9")
    return figure


if not DATA_PATH.exists():
    st.title("GB day-ahead power price and wind")
    st.error("The analysis dataset has not been built yet.")
    st.code("python -m src.pipeline\nstreamlit run app/main.py", language="bash")
    st.caption("The upstream data is public. No API key or .env file is required.")
    st.stop()

data = load_data(DATA_PATH)
required_columns = {"residual_demand_gw", "demand_actual_gw"}
if data.empty or not required_columns.issubset(data.columns):
    st.error("The analysis dataset is missing or out of date. Run `python -m src.pipeline`.")
    st.stop()

minimum_date = data["market_delivery_date"].min().date()
maximum_date = data["market_delivery_date"].max().date()
dataset_source = str(data["price_source"].mode().iloc[0])
price_short_name = "GB IMRP" if "IMRP" in dataset_source else "N2EX"

with st.sidebar:
    st.markdown("### Analysis controls")
    selected_dates = st.date_input(
        "Market delivery dates",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )
    threshold = st.slider(
        "Positive wind forecast error",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.25,
        format="%.2f GW",
        help="Event = actual wind minus the forecast available at the N2EX gate.",
    )
    st.divider()
    st.markdown("**Keyless public sources**")
    st.markdown(
        "[Elexon WINDFOR, FUELHH and INDO](https://bmrs.elexon.co.uk/api-documentation)  \n"
        "[LCCC IMRP open data](https://dp.lowcarboncontracts.uk/dataset/imrp-actuals)  \n"
        "[Nord Pool N2EX Data Portal](https://data.nordpoolgroup.com/auction/n2ex/prices)"
    )
    st.caption("All joins use UTC. Delivery labels use Europe/London time.")

if len(selected_dates) == 2:
    selected_start, selected_end = selected_dates
else:
    selected_start = selected_end = selected_dates[0]

mask = data["market_delivery_date"].dt.date.between(selected_start, selected_end)
filtered = data.loc[mask].copy()
if len(filtered) < 2:
    st.warning("Select a wider date range to run the analysis.")
    st.stop()
if filtered["market_delivery_date"].nunique() < 2:
    st.warning("Select at least two market delivery dates for clustered inference.")
    st.stop()

wind_regression = run_price_wind_regression(filtered)
residual_regression = run_price_residual_demand_regression(filtered)
day_fe_regression = run_price_residual_demand_day_fe_regression(filtered)
accuracy = summarize_forecast_accuracy(filtered, threshold)
impact_error: str | None = None
try:
    impact = analyze_forecast_error_impact(filtered, threshold)
except ValueError as exc:
    impact = None
    impact_error = str(exc)

st.markdown(
    '<div class="eyebrow">Great Britain · hourly market view</div>',
    unsafe_allow_html=True,
)
st.title("GB day-ahead price and wind generation")
st.caption(
    f"{selected_start:%d %b %Y} to {selected_end:%d %b %Y} · "
    f"{len(filtered):,} aligned hours · {price_short_name} · GBP/MWh"
)
st.markdown(
    f'<div class="takeaway">{merit_order_takeaway(residual_regression, day_fe_regression)}</div>',
    unsafe_allow_html=True,
)

metric_columns = st.columns(4)
metric_columns[0].metric(
    "Pooled slope",
    signed_money(residual_regression.slope_per_gw) + "/MWh per GW",
    help=(
        f"Day-clustered SE: £{residual_regression.standard_error_per_gw:.2f}. "
        f"95% CI: £{residual_regression.ci_low_per_gw:.2f} to "
        f"£{residual_regression.ci_high_per_gw:.2f}/MWh per GW."
    ),
)
metric_columns[1].metric(
    "Within-day slope",
    signed_money(day_fe_regression.slope_per_gw) + "/MWh per GW",
    help=(
        f"Day-clustered SE: £{day_fe_regression.standard_error_per_gw:.2f}. "
        f"95% CI: £{day_fe_regression.ci_low_per_gw:.2f} to "
        f"£{day_fe_regression.ci_high_per_gw:.2f}/MWh per GW."
    ),
)
metric_columns[2].metric("Pooled R²", f"{residual_regression.r_squared:.3f}")
metric_columns[3].metric("Within-day R²", f"{day_fe_regression.r_squared:.3f}")

merit_tab, forecast_tab, model_tab, method_tab = st.tabs(
    ["Merit-order view", "Forecast diagnostics", "Price forecast model", "Method and data"]
)

with merit_tab:
    left, right = st.columns((1.65, 1), gap="large")
    with left:
        scatter = px.scatter(
            filtered,
            x="residual_demand_gw",
            y="price_gbp_mwh",
            color="wind_actual_gw",
            color_continuous_scale="Teal",
            opacity=0.58,
            labels={
                "residual_demand_gw": "National demand minus metered wind (GW)",
                "price_gbp_mwh": f"{price_short_name} day-ahead price (£/MWh)",
                "wind_actual_gw": "Wind (GW)",
            },
            hover_data={
                "delivery_start_local": True,
                "demand_actual_gw": ":.2f",
                "wind_actual_gw": ":.2f",
            },
            title="Price versus residual demand",
        )
        x_line = np.linspace(
            filtered["residual_demand_gw"].min(),
            filtered["residual_demand_gw"].max(),
            100,
        )
        scatter.add_trace(
            go.Scatter(
                x=x_line,
                y=residual_regression.intercept + residual_regression.slope_per_gw * x_line,
                mode="lines",
                name="OLS fit",
                line=dict(color=NAVY, width=3),
                hovertemplate="OLS fit<extra></extra>",
            )
        )
        st.plotly_chart(chart_layout(scatter, 520), width="stretch")
    with right:
        st.markdown("#### Pooled and within-day results")
        st.markdown(
            f"Pooled OLS gives **{signed_money(residual_regression.slope_per_gw)}/MWh "
            f"per GW** with a day-clustered 95% interval of "
            f"**£{residual_regression.ci_low_per_gw:.2f} to "
            f"£{residual_regression.ci_high_per_gw:.2f}**. Demeaning price and "
            f"residual demand within each delivery date gives "
            f"**{signed_money(day_fe_regression.slope_per_gw)}/MWh per GW**, "
            f"with a 95% interval of **£{day_fe_regression.ci_low_per_gw:.2f} "
            f"to £{day_fe_regression.ci_high_per_gw:.2f}**."
        )
        st.markdown("#### What the fixed effects do")
        st.markdown(
            "Day fixed effects absorb gas, carbon and every other factor that is "
            "constant within a delivery date. The slope is identified from "
            "within-day changes, and its standard error is clustered by date to "
            "allow arbitrary correlation among hours in the same day."
        )
        st.info(
            "Hourly changes in outages, interconnector flows and other omitted "
            "conditions can still move price. The fixed-effects result is more "
            "credible than pooled OLS, but it is not a causal estimate."
        )

    negative_prices = filtered.loc[filtered["price_gbp_mwh"] < 0, "price_gbp_mwh"]
    negative_columns = st.columns(3)
    negative_columns[0].metric("Negative-price hours", f"{len(negative_prices):,}")
    negative_columns[1].metric(
        "Share of sample",
        f"{len(negative_prices) / len(filtered):.2%}",
    )
    negative_columns[2].metric(
        "Minimum price",
        signed_money(float(negative_prices.min()))
        if not negative_prices.empty
        else "None",
    )
    st.caption(
        "Negative prices are retained exactly as published. The analysis does not "
        "drop, winsorise or clip them."
    )

    bin_count = min(10, filtered["residual_demand_gw"].nunique())
    binned = filtered[["residual_demand_gw", "price_gbp_mwh"]].dropna().copy()
    binned["bin"] = pd.qcut(
        binned["residual_demand_gw"],
        q=bin_count,
        labels=False,
        duplicates="drop",
    )
    binned_summary = (
        binned.groupby("bin", as_index=False, observed=True)
        .agg(
            residual_demand_gw=("residual_demand_gw", "mean"),
            average_price=("price_gbp_mwh", "mean"),
            hours=("price_gbp_mwh", "size"),
        )
        .sort_values("residual_demand_gw")
    )
    binned_chart = px.line(
        binned_summary,
        x="residual_demand_gw",
        y="average_price",
        markers=True,
        custom_data=["hours"],
        labels={
            "residual_demand_gw": "Mean residual demand in bin (GW)",
            "average_price": "Mean day-ahead price (£/MWh)",
        },
        title="The merit-order curve in residual-demand bins",
    )
    binned_chart.update_traces(
        line=dict(color=TEAL, width=3),
        marker=dict(color=CORAL, size=10),
        hovertemplate=(
            "Residual demand: %{x:.2f} GW<br>Mean price: £%{y:.2f}/MWh"
            "<br>Hours: %{customdata[0]:,}<extra></extra>"
        ),
    )
    binned_chart.add_hline(y=0, line_color=NAVY, line_width=1)
    st.plotly_chart(chart_layout(binned_chart, 430), width="stretch")
    st.caption(
        "Each point is the mean price and mean residual demand for an equally "
        "sized residual-demand bin. The curved shape is hidden by a single OLS slope."
    )

    model_comparison = pd.DataFrame(
        {
            "Specification": [
                "Wind only, pooled",
                "Residual demand, pooled",
                "Residual demand, day fixed effects",
            ],
            "Slope (£/MWh per GW)": [
                wind_regression.slope_per_gw,
                residual_regression.slope_per_gw,
                day_fe_regression.slope_per_gw,
            ],
            "Day-clustered SE": [
                wind_regression.standard_error_per_gw,
                residual_regression.standard_error_per_gw,
                day_fe_regression.standard_error_per_gw,
            ],
            "95% CI": [
                (
                    f"{wind_regression.ci_low_per_gw:.2f} to "
                    f"{wind_regression.ci_high_per_gw:.2f}"
                ),
                (
                    f"{residual_regression.ci_low_per_gw:.2f} to "
                    f"{residual_regression.ci_high_per_gw:.2f}"
                ),
                (
                    f"{day_fe_regression.ci_low_per_gw:.2f} to "
                    f"{day_fe_regression.ci_high_per_gw:.2f}"
                ),
            ],
            "R²": [
                wind_regression.r_squared,
                residual_regression.r_squared,
                day_fe_regression.r_squared,
            ],
        }
    )
    st.markdown("#### Model comparison")
    st.dataframe(
        model_comparison,
        width="stretch",
        hide_index=True,
        column_config={
            "Slope (£/MWh per GW)": st.column_config.NumberColumn(format="%+.2f"),
            "Day-clustered SE": st.column_config.NumberColumn(format="%.2f"),
            "R²": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(
        "The day fixed-effects R² is a within-day R², so it is not directly "
        "comparable with the pooled R² values. The wind and residual-demand "
        f"slopes, {wind_regression.slope_per_gw:+.2f} and "
        f"{residual_regression.slope_per_gw:+.2f}, are close to equal and "
        "opposite. That is consistent with the wind-only estimate being muted "
        "when demand is left in the error term."
    )
    st.caption(
        f"Inference uses {day_fe_regression.cluster_count:,} delivery-date "
        "clusters, which is a comfortable count for cluster-robust standard errors."
    )

with forecast_tab:
    diagnostic_columns = st.columns(4)
    diagnostic_columns[0].metric("Forecast MAE", f"{accuracy.mae_gw:.2f} GW")
    diagnostic_columns[1].metric("Forecast RMSE", f"{accuracy.rmse_gw:.2f} GW")
    diagnostic_columns[2].metric(
        "Mean bias, actual - forecast",
        signed_number(accuracy.bias_gw, " GW"),
    )
    diagnostic_columns[3].metric(
        f">{threshold:g} GW positive misses",
        f"{accuracy.large_positive_miss_count:,}",
        f"{accuracy.large_positive_miss_rate:.1%} of hours",
    )

    if accuracy.bias_gw < 0:
        bias_text = (
            f"The gate-time forecast exceeded metered outturn by "
            f"{abs(accuracy.bias_gw):.2f} GW on average."
        )
    else:
        bias_text = (
            f"Metered outturn exceeded the gate-time forecast by "
            f"{accuracy.bias_gw:.2f} GW on average."
        )
    st.info(
        f"{bias_text} Coverage differences between WINDFOR and FUELHH may account "
        "for part of this bias, so it should not automatically be read as pure model error."
    )

    histogram = px.histogram(
        filtered,
        x="forecast_error_gw",
        nbins=70,
        color_discrete_sequence=[TEAL],
        labels={
            "forecast_error_gw": "Actual wind minus gate-time forecast (GW)",
            "count": "Hours",
        },
        title="Distribution of hourly wind forecast errors",
    )
    histogram.add_vline(x=0, line_color=NAVY, line_width=2)
    histogram.add_vline(x=threshold, line_color=CORAL, line_dash="dash")
    histogram.add_vline(x=-threshold, line_color=CORAL, line_dash="dash")
    st.plotly_chart(chart_layout(histogram, 430), width="stretch")

    st.markdown("#### Secondary result: forecast misses and day-ahead price")
    if impact:
        st.markdown(takeaway(impact))
        st.caption(
            f"Unadjusted 95% bootstrap interval: "
            f"{signed_money(impact.ci_low_gbp_mwh)} to "
            f"{signed_money(impact.ci_high_gbp_mwh)}/MWh. "
            "The day-ahead price was fixed before actual wind was known, so this "
            "does not test an executable intraday strategy."
        )
    else:
        st.warning(f"Threshold comparison unavailable: {impact_error}")

    event_frame = filtered.copy()
    event_frame["group"] = np.where(
        event_frame["forecast_error_gw"] > threshold,
        f"Actual > forecast by {threshold:g} GW",
        "All other hours",
    )
    group_summary = (
        event_frame.groupby("group", as_index=False, observed=True)
        .agg(average_price=("price_gbp_mwh", "mean"), hours=("price_gbp_mwh", "size"))
        .sort_values("average_price")
    )
    comparison = px.bar(
        group_summary,
        x="group",
        y="average_price",
        text="hours",
        color="group",
        color_discrete_sequence=[NAVY, TEAL],
        labels={"group": "", "average_price": "Average price (£/MWh)", "hours": "Hours"},
        title="Average day-ahead price by forecast-error regime",
    )
    comparison.update_traces(texttemplate="n=%{text}", textposition="outside")
    comparison.update_layout(showlegend=False)
    st.plotly_chart(chart_layout(comparison, 380), width="stretch")

    with st.expander("Open hourly forecast, outturn and price chart"):
        series = make_subplots(specs=[[{"secondary_y": True}]])
        series.add_trace(
            go.Scatter(
                x=filtered["delivery_start_utc"],
                y=filtered["wind_forecast_gw"],
                name="Gate-time forecast",
                line=dict(color=GOLD, width=2, dash="dot"),
            ),
            secondary_y=False,
        )
        series.add_trace(
            go.Scatter(
                x=filtered["delivery_start_utc"],
                y=filtered["wind_actual_gw"],
                name="Actual wind",
                line=dict(color=TEAL, width=2),
            ),
            secondary_y=False,
        )
        series.add_trace(
            go.Scatter(
                x=filtered["delivery_start_utc"],
                y=filtered["price_gbp_mwh"],
                name=f"{price_short_name} price",
                line=dict(color=CORAL, width=1.5),
            ),
            secondary_y=True,
        )
        series.update_yaxes(title_text="Wind generation (GW)", secondary_y=False)
        series.update_yaxes(title_text="Price (£/MWh)", secondary_y=True)
        series.update_xaxes(title_text="Delivery start (UTC)", rangeslider_visible=True)
        series.update_layout(hovermode="x unified")
        st.plotly_chart(chart_layout(series, 540), width="stretch")

    display_columns = [
        "delivery_start_local",
        "market_delivery_date",
        "demand_actual_gw",
        "wind_forecast_gw",
        "wind_actual_gw",
        "residual_demand_gw",
        "forecast_error_gw",
        "price_gbp_mwh",
        "forecast_published_at_utc",
    ]
    st.markdown("#### Aligned observations")
    st.dataframe(
        filtered[display_columns],
        width="stretch",
        hide_index=True,
        column_config={
            "delivery_start_local": st.column_config.DatetimeColumn("GB delivery start"),
            "market_delivery_date": st.column_config.DateColumn("Market delivery date"),
            "demand_actual_gw": st.column_config.NumberColumn("Demand (GW)", format="%.2f"),
            "wind_forecast_gw": st.column_config.NumberColumn("Wind forecast (GW)", format="%.2f"),
            "wind_actual_gw": st.column_config.NumberColumn("Wind actual (GW)", format="%.2f"),
            "residual_demand_gw": st.column_config.NumberColumn(
                "Residual demand (GW)", format="%.2f"
            ),
            "forecast_error_gw": st.column_config.NumberColumn(
                "Forecast error (GW)", format="%+.2f"
            ),
            "price_gbp_mwh": st.column_config.NumberColumn("Price (£/MWh)", format="£%.2f"),
            "forecast_published_at_utc": st.column_config.DatetimeColumn("Forecast published"),
        },
    )
    download = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        download,
        file_name="gb_day_ahead_wind_filtered.csv",
        mime="text/csv",
    )

with model_tab:
    if not (MODEL_METRICS_PATH.exists() and MODEL_PREDICTIONS_PATH.exists()):
        st.warning("Forecast model outputs are missing. Build them offline, then reload.")
        st.code("python -m src.ml", language="bash")
    else:
        model_metrics, model_predictions = load_model_outputs(
            MODEL_METRICS_PATH,
            MODEL_PREDICTIONS_PATH,
            MODEL_METRICS_PATH.stat().st_mtime,
        )
        if model_metrics["source_csv_sha256"] != source_hash(
            DATA_PATH, DATA_PATH.stat().st_mtime
        ):
            st.warning(
                "These model outputs were built from a different version of "
                "`data/merged_clean.csv`. Rerun `python -m src.ml` to refresh them."
            )

        evaluation = model_metrics["evaluation"]
        point = model_metrics["point"]
        comparisons = model_metrics["comparisons"]
        wind_value = model_metrics["wind_ablation"]["wind_value"]
        quantile = model_metrics["quantile"]
        classifier = model_metrics["classifier"]

        st.markdown("### Forecasting the hourly day-ahead price before the gate")
        st.markdown(
            f"**Target:** {model_metrics['target']}. **Information cutoff:** 09:50 "
            f"Europe/London on the day before delivery. **Evaluation:** "
            f"{evaluation['folds']} monthly walk-forward folds, "
            f"{pd.Timestamp(evaluation['test_start']):%d %b %Y} to "
            f"{pd.Timestamp(evaluation['test_end']):%d %b %Y}, "
            f"{evaluation['predictions_per_model']:,} unseen hours per model. Each "
            f"fold is refit on available earlier market days at the first gate of its month."
        )
        indo_path = DATA_PATH.with_name("indo_releases.csv.gz")
        if not indo_path.exists() or model_metrics.get("indo_sha256") != source_hash(
            indo_path, indo_path.stat().st_mtime
        ):
            st.warning("The INDO release archive is missing or differs from the model input.")
        st.info(
            f"**{model_metrics['timing_label']}.** Wind and both demand readings "
            "are checked against the forecast gate. "
            + ("Price lags and training labels use the supplied release history. "
               if "price_releases_sha256" in model_metrics else
               "Historical IMRP release times are unavailable. Price lags and training "
               "labels assume earlier auction results were available. ")
            + "Metrics cover the full test period and ignore the sidebar date filter."
        )

        model_cards = st.columns(4)
        gbm_vs_yesterday = comparisons["gbm_vs_persistence_1d"]
        model_cards[0].metric("Gradient boosting MAE", f"£{point['gbm']['mae']:.2f}/MWh")
        model_cards[1].metric(
            "vs yesterday's price",
            f"{signed_money(gbm_vs_yesterday['difference_gbp_mwh'])}/MWh",
            help=(
                f"Change in MAE. 95% delivery-day bootstrap CI: "
                f"£{gbm_vs_yesterday['ci_low']:.2f} to £{gbm_vs_yesterday['ci_high']:.2f}."
            ),
        )
        model_cards[2].metric(
            "MAE cost of removing wind",
            f"{signed_money(wind_value['difference_gbp_mwh'])}/MWh",
            help=(
                f"95% delivery-day bootstrap CI: £{wind_value['ci_low']:.2f} to "
                f"£{wind_value['ci_high']:.2f}."
            ),
        )
        model_cards[3].metric(
            "P10–P90 coverage",
            f"{quantile['coverage_p10_p90']:.1%}",
            help="Share of test hours inside the 80% prediction band. Nominal: 80%.",
        )

        st.markdown("#### Model comparison on identical test hours")
        comparison_rows = []
        for name, values in point.items():
            change = comparisons.get(f"gbm_vs_{name}")
            comparison_rows.append(
                {
                    "Model": values["label"],
                    "MAE (£/MWh)": values["mae"],
                    "RMSE (£/MWh)": values["rmse"],
                    "Out-of-sample R²": values["r_squared"],
                    "Boosting MAE minus this model": (
                        f"{signed_money(change['difference_gbp_mwh'])} "
                        f"[{change['ci_low']:.2f}, {change['ci_high']:.2f}]"
                        if change
                        else "—"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(comparison_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "MAE (£/MWh)": st.column_config.NumberColumn(format="£%.2f"),
                "RMSE (£/MWh)": st.column_config.NumberColumn(format="£%.2f"),
                "Out-of-sample R²": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            f"Boosting beat yesterday's price in "
            f"{model_metrics['months_gbm_beats_yesterday']} of "
            f"{model_metrics['months']} test months. Brackets are 95% intervals from "
            f"{wind_value['clusters']} resampled delivery days. Pooled scores are "
            "computed over all test hours, not averaged across months."
        )

        st.markdown("#### Do gate-time wind forecasts add predictive value?")
        ablation = model_metrics["wind_ablation"]
        st.markdown(
            f"Refitting boosting on the same folds without the wind forecast raises "
            f"MAE from **£{ablation['with_wind_mae']:.2f}** to "
            f"**£{ablation['without_wind_mae']:.2f}/MWh**, a change of "
            f"**{signed_money(wind_value['difference_gbp_mwh'])}** (95% CI "
            f"£{wind_value['ci_low']:.2f} to £{wind_value['ci_high']:.2f}). This "
            "measures incremental predictive value beyond lagged prices, lagged "
            "demand and the calendar. It is not a causal effect."
        )
        monthly = pd.DataFrame(model_metrics["monthly"])
        monthly["month_start"] = pd.to_datetime(monthly["month"])
        monthly_figure = go.Figure()
        for column, label, colour, dash in (
            ("mae_persistence_1d", "Yesterday, same hour", GOLD, "solid"),
            ("mae_gbm_no_wind", "Boosting without wind", CORAL, "dash"),
            ("mae_gbm", "Boosting with wind", TEAL, "solid"),
        ):
            monthly_figure.add_trace(
                go.Scatter(
                    x=monthly["month_start"],
                    y=monthly[column],
                    name=label,
                    mode="lines+markers",
                    line=dict(color=colour, width=3, dash=dash),
                    hovertemplate="%{x|%b %Y}: £%{y:.2f}<extra>" + label + "</extra>",
                )
            )
        monthly_figure.update_layout(title="Monthly MAE (£/MWh)")
        monthly_figure.update_yaxes(title="MAE (£/MWh)", rangemode="tozero")
        st.plotly_chart(chart_layout(monthly_figure, 380), width="stretch")

        st.markdown("#### Selected week: actual price and prediction band")
        week_starts = (
            model_predictions["market_delivery_date"]
            .dt.to_period("W-SUN")
            .dt.start_time.drop_duplicates()
            .sort_values()
        )
        selected_week = st.selectbox(
            "Week beginning",
            options=list(week_starts),
            index=len(week_starts) - 2,
            format_func=lambda value: f"{value:%d %b %Y}",
        )
        week = model_predictions[
            model_predictions["market_delivery_date"].between(
                selected_week, selected_week + pd.Timedelta(days=6)
            )
        ]
        band_figure = go.Figure()
        band_figure.add_trace(
            go.Scatter(
                x=week["delivery_start_local"], y=week["q90"], mode="lines",
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            )
        )
        band_figure.add_trace(
            go.Scatter(
                x=week["delivery_start_local"], y=week["q10"], mode="lines",
                line=dict(width=0), fill="tonexty", fillcolor="rgba(8,127,140,0.18)",
                name="P10–P90 band", hovertemplate="P10 £%{y:.2f}<extra></extra>",
            )
        )
        band_figure.add_trace(
            go.Scatter(
                x=week["delivery_start_local"], y=week["q50"], mode="lines",
                name="P50 (median model)", line=dict(color=TEAL, width=1.5, dash="dot"),
                hovertemplate="P50 £%{y:.2f}<extra></extra>",
            )
        )
        band_figure.add_trace(
            go.Scatter(
                x=week["delivery_start_local"], y=week["pred_gbm"], mode="lines",
                name="Boosting forecast (squared error)", line=dict(color=TEAL, width=2.5),
                hovertemplate="Forecast £%{y:.2f}<extra></extra>",
            )
        )
        band_figure.add_trace(
            go.Scatter(
                x=week["delivery_start_local"], y=week["price_gbp_mwh"], mode="lines",
                name="Actual price", line=dict(color=NAVY, width=2.5),
                hovertemplate="Actual £%{y:.2f}<extra></extra>",
            )
        )
        band_figure.update_yaxes(title="£/MWh")
        st.plotly_chart(chart_layout(band_figure, 440), width="stretch")
        week_inside = week["price_gbp_mwh"].between(week["q10"], week["q90"])
        week_columns = st.columns(3)
        week_columns[0].metric(
            "Selected week: boosting MAE",
            f"£{(week['price_gbp_mwh'] - week['pred_gbm']).abs().mean():.2f}",
        )
        week_columns[1].metric(
            "Selected week: yesterday MAE",
            f"£{(week['price_gbp_mwh'] - week['pred_persistence_1d']).abs().mean():.2f}",
        )
        week_columns[2].metric("Selected week: band coverage", f"{week_inside.mean():.0%}")

        st.markdown("#### Interval diagnostics (full test period)")
        interval_left, interval_right = st.columns((1.6, 1), gap="large")
        with interval_left:
            coverage_figure = go.Figure(
                go.Bar(
                    x=monthly["month_start"],
                    y=monthly["interval_coverage"],
                    marker_color=TEAL,
                    hovertemplate="%{x|%b %Y}: %{y:.1%}<extra></extra>",
                    name="Coverage",
                )
            )
            coverage_figure.add_hline(
                y=quantile["nominal_coverage"], line_dash="dash", line_color=CORAL,
                annotation_text="80% nominal",
            )
            coverage_figure.update_layout(title="P10–P90 coverage by month", showlegend=False)
            coverage_figure.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(chart_layout(coverage_figure, 340), width="stretch")
        with interval_right:
            st.markdown(
                f"- Coverage: **{quantile['coverage_p10_p90']:.1%}** against 80% nominal\n"
                f"- Mean band width: **£{quantile['mean_width_gbp_mwh']:.2f}/MWh**\n"
                f"- Raw quantile crossing before sorting: "
                f"**{quantile['raw_crossing_rate']:.2%}** of hours\n"
                f"- Pinball loss: P10 **{quantile['pinball_loss']['q10']:.2f}**, "
                f"P50 **{quantile['pinball_loss']['q50']:.2f}**, "
                f"P90 **{quantile['pinball_loss']['q90']:.2f}**\n"
                f"- P50 MAE: **£{quantile['p50_mae']:.2f}/MWh**"
            )
            if quantile["coverage_p10_p90"] < quantile["nominal_coverage"]:
                st.caption(
                    "The band is too narrow overall: realised prices fall outside "
                    "it more often than the nominal 20%."
                )

        st.markdown("#### Negative-price classifier")
        st.markdown(
            f"Target: {classifier['target']}. The test period has "
            f"**{classifier['test_events']} negative hours out of "
            f"{classifier['test_hours']:,} ({classifier['test_prevalence']:.2%})**. "
            f"The alert threshold is fixed in advance at "
            f"**{classifier['alert_threshold']:.0%}** probability and was not tuned on "
            f"test outcomes. The Brier reference forecasts each fold's training "
            f"prevalence for every hour (**{classifier['reference_brier']:.4f}**)."
        )
        classifier_rows = [
            {
                "Model": values["label"],
                "Average precision": values["average_precision"],
                "ROC AUC": values["roc_auc"],
                "Brier": values["brier"],
                "Alerts": values["alerts"],
                "Precision": values["precision"],
                "Recall": values["recall"],
            }
            for values in classifier["models"].values()
        ]
        classifier_left, classifier_right = st.columns((1, 1), gap="large")
        with classifier_left:
            st.dataframe(
                pd.DataFrame(classifier_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "Average precision": st.column_config.NumberColumn(format="%.3f"),
                    "ROC AUC": st.column_config.NumberColumn(format="%.3f"),
                    "Brier": st.column_config.NumberColumn(format="%.4f"),
                    "Precision": st.column_config.NumberColumn(format="%.2f"),
                    "Recall": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(
                f"Average precision should be read against the test prevalence of "
                f"{classifier['test_prevalence']:.3f}, the score of an uninformative model."
            )
        with classifier_right:
            pr_figure = go.Figure()
            labels = model_predictions["is_negative"].astype(bool)
            for name, colour in (("logistic", NAVY), ("gbm", TEAL)):
                precision, recall, _ = precision_recall_curve(
                    labels, model_predictions[f"prob_negative_{name}"]
                )
                pr_figure.add_trace(
                    go.Scatter(
                        x=recall, y=precision, mode="lines",
                        name=classifier["models"][name]["label"],
                        line=dict(color=colour, width=2.5),
                    )
                )
            pr_figure.add_hline(
                y=classifier["test_prevalence"], line_dash="dash", line_color=CORAL,
                annotation_text="Prevalence",
            )
            pr_figure.update_layout(title="Precision–recall curve")
            pr_figure.update_xaxes(title="Recall", range=[0, 1])
            pr_figure.update_yaxes(title="Precision", range=[0, 1.02])
            st.plotly_chart(chart_layout(pr_figure, 360), width="stretch")

        monthly_classifier = pd.DataFrame(model_metrics["classifier_monthly"])
        monthly_display = pd.DataFrame(
            {
                "Month": monthly_classifier["month"],
                "Negative hours": monthly_classifier["events"],
                "Logistic alerts": monthly_classifier["logistic_alerts"],
                "Logistic false alerts": monthly_classifier["logistic_false_alerts"],
                "Logistic recall": monthly_classifier["logistic_recall"].map(
                    lambda v: optional_number(v, "{:.2f}")
                ),
                "Logistic precision": monthly_classifier["logistic_precision"].map(
                    lambda v: optional_number(v, "{:.2f}")
                ),
                "Boosting alerts": monthly_classifier["gbm_alerts"],
                "Boosting false alerts": monthly_classifier["gbm_false_alerts"],
                "Boosting recall": monthly_classifier["gbm_recall"].map(
                    lambda v: optional_number(v, "{:.2f}")
                ),
                "Logistic Brier": monthly_classifier["logistic_brier"].map("{:.4f}".format),
                "Boosting Brier": monthly_classifier["gbm_brier"].map("{:.4f}".format),
                "Reference Brier": monthly_classifier["reference_brier"].map("{:.4f}".format),
            }
        )
        with st.expander("Monthly classifier results"):
            st.dataframe(monthly_display, hide_index=True, width="stretch")
            st.caption(
                "Recall is unavailable in months with no negative hours. Precision is "
                "unavailable in months with no alerts."
            )

        st.markdown(
            '<p class="fine-print">IMRP is a weighted EPEX and Nord Pool day-ahead '
            "reference, so this does not forecast the exact N2EX clearing price. No "
            "trading profit is simulated. Hyperparameters were fixed before "
            "evaluation and not tuned.</p>",
            unsafe_allow_html=True,
        )

with method_tab:
    st.markdown("### Reproducible, keyless data path")
    st.markdown(
        """
        1. **Price:** The included sample uses LCCC's OGL-licensed GB IMRP, the
           weighted EPEX and Nord Pool day-ahead indices. The CLI can fetch the
           exact recent public N2EX curve with `--price-source n2ex`.
        2. **Forecast:** Elexon `WINDFOR` publications are filtered to the latest
           forecast available no later than the 09:50 GB N2EX auction gate.
        3. **Wind outturn:** Elexon `FUELHH` wind readings are averaged from two
           half-hours into each UTC delivery hour.
        4. **Demand:** Elexon `INDO` national demand is aggregated the same way.
           Residual demand is INDO minus metered wind outturn. INDO includes
           transmission losses but excludes station transformer load, pumped
           storage demand and interconnector demand. ITSDO includes those loads;
           INDO is used because it is the cleaner national generation requirement.
        5. **Join:** Every series joins on the real UTC interval start. No hour is
           inferred by halving a settlement-period number, so clock-change days
           remain unambiguous.
        """
    )

    quality_columns = st.columns(4)
    quality_columns[0].metric("Complete aligned hours", f"{len(data):,}")
    quality_columns[1].metric("Product days", data["market_delivery_date"].nunique())
    quality_columns[2].metric(
        "Two-HH wind coverage",
        f"{data['half_hours_observed'].eq(2).mean():.1%}",
    )
    quality_columns[3].metric(
        "Two-HH demand coverage",
        f"{data['demand_half_hours_observed'].eq(2).mean():.1%}",
    )

    after_gate = int(
        (data["forecast_published_at_utc"] > data["forecast_cutoff_utc"]).sum()
    )
    st.markdown("#### Point-in-time audit")
    st.markdown(
        f"Forecast rows published after the auction cutoff: **{after_gate}**. "
        f"Forecast age across the sample is "
        f"**{data['forecast_age_hours'].min():.0f} to "
        f"{data['forecast_age_hours'].max():.0f} hours** at delivery."
    )

    st.markdown(
        """
        ### Interpretation limits

        INDO is measured from operational transmission-system metering. Most
        embedded wind and solar therefore appear as lower demand rather than
        visible generation. Subtracting FUELHH wind removes the metered wind
        fleet; embedded generation is already netted through INDO. WINDFOR and
        FUELHH do not necessarily cover identical fleets, which may explain part
        of the forecast-versus-outturn bias.

        Day fixed effects absorb gas, carbon and every other factor that is
        constant within a delivery date. This avoids replacing NBP day-ahead
        gas with the free ONS SAP series, which is an on-the-day cash-out
        measure. The remaining within-day slope can still reflect hourly
        outages, flows and other omitted conditions. All regression standard
        errors are clustered by market delivery date.

        The forecast-error price comparison remains secondary. Actual wind is
        learned after the day-ahead price is fixed, so that comparison cannot
        establish an executable intraday signal by itself.
        """
    )
    st.markdown(
        '<p class="fine-print">No API key, account credential or secret is read or stored by this project.</p>',
        unsafe_allow_html=True,
    )
