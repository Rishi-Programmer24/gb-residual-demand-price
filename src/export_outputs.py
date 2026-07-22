"""Export the headline tables and charts from the committed analysis dataset."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics import (
    analyze_forecast_error_impact,
    run_price_residual_demand_day_fe_regression,
    run_price_residual_demand_regression,
    run_price_wind_regression,
    summarize_forecast_accuracy,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "merged_clean.csv"
README_PATH = PROJECT_ROOT / "README.md"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
CHART_DIR = OUTPUT_ROOT / "charts"
TABLE_DIR = OUTPUT_ROOT / "tables"

TEAL = "#087F8C"
NAVY = "#19324D"
CORAL = "#E76F51"
GOLD = "#E9C46A"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in (
        "delivery_start_utc",
        "delivery_end_utc",
        "forecast_published_at_utc",
        "forecast_cutoff_utc",
    ):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def residual_demand_bins(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame[["residual_demand_gw", "price_gbp_mwh"]].dropna().copy()
    values["decile"] = (
        pd.qcut(values["residual_demand_gw"], 10, labels=False, duplicates="drop")
        + 1
    )
    return (
        values.groupby("decile", as_index=False, observed=True)
        .agg(
            mean_residual_demand_gw=("residual_demand_gw", "mean"),
            mean_price_gbp_mwh=("price_gbp_mwh", "mean"),
            hours=("price_gbp_mwh", "size"),
        )
        .sort_values("decile")
    )


def build_snapshot(
    frame: pd.DataFrame,
    *,
    computed_on: date = date(2026, 7, 22),
) -> dict[str, object]:
    wind = run_price_wind_regression(frame)
    pooled = run_price_residual_demand_regression(frame)
    day_fe = run_price_residual_demand_day_fe_regression(frame)
    accuracy = summarize_forecast_accuracy(frame, 2.0)
    impact = analyze_forecast_error_impact(frame, 2.0)
    bins = residual_demand_bins(frame)
    negative = frame.loc[frame["price_gbp_mwh"] < 0, "price_gbp_mwh"]
    published = pd.to_datetime(frame["forecast_published_at_utc"], utc=True)
    cutoff = pd.to_datetime(frame["forecast_cutoff_utc"], utc=True)

    day_fe_values = day_fe.as_dict()
    day_fe_values["intercept"] = None
    return {
        "figures_computed_on": computed_on.isoformat(),
        "sample_start": str(frame["market_delivery_date"].min()),
        "sample_end": str(frame["market_delivery_date"].max()),
        "aligned_hours": int(len(frame)),
        "delivery_date_clusters": int(frame["market_delivery_date"].nunique()),
        "pooled_residual_demand": pooled.as_dict(),
        "day_fe_residual_demand": day_fe_values,
        "wind_only": wind.as_dict(),
        "forecast_accuracy": accuracy.as_dict(),
        "forecast_error_price_comparison": impact.as_dict(),
        "negative_price_hours": int(len(negative)),
        "negative_price_share": float(len(negative) / len(frame)),
        "minimum_price_gbp_mwh": float(negative.min()),
        "lowest_decile_mean_price_gbp_mwh": float(
            bins.iloc[0]["mean_price_gbp_mwh"]
        ),
        "highest_decile_mean_price_gbp_mwh": float(
            bins.iloc[-1]["mean_price_gbp_mwh"]
        ),
        "forecasts_selected_after_gate": int((published > cutoff).sum()),
        "two_half_hour_wind_coverage": float(
            frame["half_hours_observed"].eq(2).mean()
        ),
        "two_half_hour_demand_coverage": float(
            frame["demand_half_hours_observed"].eq(2).mean()
        ),
    }


def expected_readme_facts(snapshot: dict[str, object]) -> list[str]:
    pooled = snapshot["pooled_residual_demand"]
    day_fe = snapshot["day_fe_residual_demand"]
    wind = snapshot["wind_only"]
    accuracy = snapshot["forecast_accuracy"]
    impact = snapshot["forecast_error_price_comparison"]
    assert isinstance(pooled, dict)
    assert isinstance(day_fe, dict)
    assert isinstance(wind, dict)
    assert isinstance(accuracy, dict)
    assert isinstance(impact, dict)

    start_value = pd.Timestamp(str(snapshot["sample_start"]))
    end_value = pd.Timestamp(str(snapshot["sample_end"]))
    computed_value = pd.Timestamp(str(snapshot["figures_computed_on"]))
    start = f"{start_value.day} {start_value:%B %Y}"
    end = f"{end_value.day} {end_value:%B %Y}"
    computed = f"{computed_value.day} {computed_value:%B %Y}"
    return [
        f"{start} to {end}",
        f"Figures computed **{computed}**",
        f"{snapshot['aligned_hours']:,}",
        f"**{snapshot['delivery_date_clusters']:,} delivery-date clusters**",
        f"**+£{pooled['slope_per_gw']:.2f}/MWh per additional GW**",
        f"day-clustered SE **£{pooled['standard_error_per_gw']:.2f}**",
        f"95% CI **£{pooled['ci_low_per_gw']:.2f} to £{pooled['ci_high_per_gw']:.2f}**",
        f"R² **{pooled['r_squared']:.3f}**",
        f"**+£{day_fe['slope_per_gw']:.2f}/MWh per additional GW**",
        f"day-clustered SE **£{day_fe['standard_error_per_gw']:.2f}**",
        f"95% CI **£{day_fe['ci_low_per_gw']:.2f} to £{day_fe['ci_high_per_gw']:.2f}**",
        f"within R² **{day_fe['r_squared']:.3f}**",
        f"**-£{abs(wind['slope_per_gw']):.2f}/MWh per additional GW**",
        f"day-clustered SE **£{wind['standard_error_per_gw']:.2f}**",
        f"95% CI **-£{abs(wind['ci_low_per_gw']):.2f} to "
        f"-£{abs(wind['ci_high_per_gw']):.2f}**",
        f"R² **{wind['r_squared']:.3f}**",
        f"**£{snapshot['lowest_decile_mean_price_gbp_mwh']:.2f}/MWh**",
        f"**£{snapshot['highest_decile_mean_price_gbp_mwh']:.2f}/MWh**",
        f"**{snapshot['negative_price_hours']:,} negative-price hours**",
        f"**{snapshot['negative_price_share']:.2%}**",
        f"**-£{abs(snapshot['minimum_price_gbp_mwh']):.2f}/MWh**",
        f"MAE: **{accuracy['mae_gw']:.2f} GW**",
        f"RMSE: **{accuracy['rmse_gw']:.2f} GW**",
        f"actual minus forecast: **{accuracy['bias_gw']:.2f} GW**",
        f"**{accuracy['large_positive_miss_count']:,} hours**",
        f"**{accuracy['large_positive_miss_rate']:.1%}** of the sample",
        f"gate cutoff: **{snapshot['forecasts_selected_after_gate']}**",
        f"**£{abs(impact['difference_gbp_mwh']):.2f}/MWh lower**",
        f"**-£{abs(impact['ci_low_gbp_mwh']):.2f} to "
        f"+£{impact['ci_high_gbp_mwh']:.2f}/MWh**",
    ]


def validate_readme(
    snapshot: dict[str, object],
    readme_path: Path = README_PATH,
) -> None:
    readme = " ".join(readme_path.read_text(encoding="utf-8").split())
    missing = [
        fact
        for fact in expected_readme_facts(snapshot)
        if " ".join(fact.split()) not in readme
    ]
    if missing:
        joined = "\n  - ".join(missing)
        raise RuntimeError(f"README snapshot is stale or incomplete:\n  - {joined}")


def _write_chart(figure: go.Figure, filename: str) -> None:
    figure.update_layout(
        template="plotly_white",
        font=dict(color=NAVY),
        margin=dict(l=40, r=30, t=70, b=40),
    )
    figure.write_html(
        CHART_DIR / filename,
        include_plotlyjs="cdn",
        full_html=True,
    )


def export_charts(frame: pd.DataFrame, bins: pd.DataFrame) -> None:
    pooled = run_price_residual_demand_regression(frame)

    scatter = px.scatter(
        frame,
        x="residual_demand_gw",
        y="price_gbp_mwh",
        color="wind_actual_gw",
        opacity=0.55,
        color_continuous_scale="Teal",
        labels={
            "residual_demand_gw": "INDO minus metered wind (GW)",
            "price_gbp_mwh": "GB day-ahead price (£/MWh)",
            "wind_actual_gw": "Metered wind (GW)",
        },
        title="GB day-ahead price versus residual demand",
    )
    x_line = np.linspace(
        frame["residual_demand_gw"].min(),
        frame["residual_demand_gw"].max(),
        100,
    )
    scatter.add_trace(
        go.Scatter(
            x=x_line,
            y=pooled.intercept + pooled.slope_per_gw * x_line,
            name="Pooled OLS fit",
            mode="lines",
            line=dict(color=NAVY, width=3),
        )
    )
    _write_chart(scatter, "01_price_vs_residual_demand.html")

    merit_order = px.line(
        bins,
        x="mean_residual_demand_gw",
        y="mean_price_gbp_mwh",
        markers=True,
        custom_data=["decile", "hours"],
        labels={
            "mean_residual_demand_gw": "Mean residual demand (GW)",
            "mean_price_gbp_mwh": "Mean day-ahead price (£/MWh)",
        },
        title="Binned residual-demand merit-order curve",
    )
    merit_order.update_traces(
        line=dict(color=TEAL, width=3),
        marker=dict(color=CORAL, size=10),
    )
    merit_order.add_hline(y=0, line_color=NAVY, line_width=1)
    _write_chart(merit_order, "02_binned_merit_order_curve.html")

    histogram = px.histogram(
        frame,
        x="forecast_error_gw",
        nbins=70,
        color_discrete_sequence=[TEAL],
        labels={
            "forecast_error_gw": "Actual minus gate-time wind forecast (GW)",
            "count": "Hours",
        },
        title="Hourly wind forecast errors",
    )
    histogram.add_vline(x=0, line_color=NAVY, line_width=2)
    histogram.add_vline(x=2, line_color=CORAL, line_dash="dash")
    histogram.add_vline(x=-2, line_color=CORAL, line_dash="dash")
    _write_chart(histogram, "03_forecast_error_distribution.html")

    events = frame.assign(
        group=np.where(
            frame["forecast_error_gw"] > 2,
            "Actual exceeds forecast by more than 2 GW",
            "All other hours",
        )
    )
    event_summary = (
        events.groupby("group", as_index=False, observed=True)
        .agg(
            average_price_gbp_mwh=("price_gbp_mwh", "mean"),
            hours=("price_gbp_mwh", "size"),
        )
        .sort_values("average_price_gbp_mwh")
    )
    comparison = px.bar(
        event_summary,
        x="group",
        y="average_price_gbp_mwh",
        text="hours",
        color="group",
        color_discrete_sequence=[NAVY, TEAL],
        labels={
            "group": "",
            "average_price_gbp_mwh": "Average price (£/MWh)",
        },
        title="Day-ahead price by wind forecast-error regime",
    )
    comparison.update_layout(showlegend=False)
    _write_chart(comparison, "04_forecast_error_price_comparison.html")

    series = make_subplots(specs=[[{"secondary_y": True}]])
    series.add_trace(
        go.Scatter(
            x=frame["delivery_start_utc"],
            y=frame["wind_forecast_gw"],
            name="Gate-time wind forecast",
            line=dict(color=GOLD, width=1),
        ),
        secondary_y=False,
    )
    series.add_trace(
        go.Scatter(
            x=frame["delivery_start_utc"],
            y=frame["wind_actual_gw"],
            name="Metered wind",
            line=dict(color=TEAL, width=1),
        ),
        secondary_y=False,
    )
    series.add_trace(
        go.Scatter(
            x=frame["delivery_start_utc"],
            y=frame["price_gbp_mwh"],
            name="GB IMRP",
            line=dict(color=CORAL, width=1),
        ),
        secondary_y=True,
    )
    series.update_layout(title="Hourly wind and GB day-ahead price")
    series.update_yaxes(title_text="Wind (GW)", secondary_y=False)
    series.update_yaxes(title_text="Price (£/MWh)", secondary_y=True)
    _write_chart(series, "05_hourly_wind_and_price.html")


def export_outputs() -> dict[str, object]:
    frame = load_data()
    snapshot = build_snapshot(frame)
    validate_readme(snapshot)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    bins = residual_demand_bins(frame)
    snapshot_path = OUTPUT_ROOT / "analysis_summary.json"
    snapshot_path.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    models = pd.DataFrame(
        [
            {"specification": "wind_only_pooled", **snapshot["wind_only"]},
            {
                "specification": "residual_demand_pooled",
                **snapshot["pooled_residual_demand"],
            },
            {
                "specification": "residual_demand_day_fe",
                **snapshot["day_fe_residual_demand"],
            },
        ]
    )
    models.to_csv(TABLE_DIR / "model_results.csv", index=False)
    bins.to_csv(TABLE_DIR / "residual_demand_deciles.csv", index=False)

    forecast = pd.DataFrame(
        [
            {"metric": key, "value": value}
            for key, value in snapshot["forecast_accuracy"].items()
        ]
    )
    forecast.to_csv(TABLE_DIR / "forecast_accuracy.csv", index=False)
    export_charts(frame, bins)

    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    (OUTPUT_ROOT / "reproducibility_check.txt").write_text(
        "\n".join(
            [
                "PASS: README figures match data/merged_clean.csv",
                f"Figures computed: {snapshot['figures_computed_on']}",
                f"Aligned hours: {snapshot['aligned_hours']:,}",
                f"Delivery-date clusters: {snapshot['delivery_date_clusters']:,}",
                f"CSV SHA-256: {digest}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return snapshot


if __name__ == "__main__":
    result = export_outputs()
    print(
        f"Saved outputs for {result['aligned_hours']:,} hours and "
        f"{result['delivery_date_clusters']:,} delivery-date clusters to "
        f"{OUTPUT_ROOT}"
    )
