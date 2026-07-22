"""Clean and align the public GB market datasets on UTC interval starts."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


LONDON = ZoneInfo("Europe/London")
UTC = ZoneInfo("UTC")


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def _gate_cutoff_utc(delivery_day: date) -> pd.Timestamp:
    """N2EX gate is 09:50 Europe/London time on the day before delivery."""
    local_cutoff = datetime.combine(
        delivery_day - timedelta(days=1), time(9, 50), tzinfo=LONDON
    )
    return pd.Timestamp(local_cutoff.astimezone(UTC))


def select_gate_forecast(raw_forecasts: pd.DataFrame) -> pd.DataFrame:
    """Select the latest WINDFOR publication available at the N2EX gate.

    The comparison uses actual UTC interval starts, not a naïve period-to-hour
    mapping. This remains correct on 23- and 25-hour GB clock-change days.
    """
    _require_columns(
        raw_forecasts,
        {"publishTime", "startTime", "generation"},
        "WINDFOR data",
    )
    forecasts = raw_forecasts.copy()
    forecasts["forecast_published_at_utc"] = pd.to_datetime(
        forecasts["publishTime"], utc=True, errors="coerce"
    )
    forecasts["delivery_start_utc"] = pd.to_datetime(
        forecasts["startTime"], utc=True, errors="coerce"
    )
    forecasts["wind_forecast_mw"] = pd.to_numeric(
        forecasts["generation"], errors="coerce"
    )
    forecasts = forecasts.dropna(
        subset=[
            "forecast_published_at_utc",
            "delivery_start_utc",
            "wind_forecast_mw",
        ]
    )
    # N2EX's labelled delivery day begins with the 23:00-00:00 GB hour on
    # the preceding calendar date. Shifting local interval starts by one hour
    # maps each product back to the delivery date used by Nord Pool.
    forecasts["market_delivery_date"] = (
        forecasts["delivery_start_utc"]
        .dt.tz_convert(LONDON)
        .add(pd.Timedelta(hours=1))
        .dt.date
    )
    cutoffs = {
        delivery_day: _gate_cutoff_utc(delivery_day)
        for delivery_day in forecasts["market_delivery_date"].unique()
    }
    forecasts["forecast_cutoff_utc"] = forecasts["market_delivery_date"].map(cutoffs)
    eligible = forecasts[
        forecasts["forecast_published_at_utc"] <= forecasts["forecast_cutoff_utc"]
    ].copy()

    if eligible.empty:
        return pd.DataFrame(
            columns=[
                "delivery_start_utc",
                "wind_forecast_mw",
                "forecast_published_at_utc",
                "forecast_cutoff_utc",
            ]
        )

    selected = (
        eligible.sort_values("forecast_published_at_utc")
        .drop_duplicates("delivery_start_utc", keep="last")
        .loc[
            :,
            [
                "delivery_start_utc",
                "wind_forecast_mw",
                "forecast_published_at_utc",
                "forecast_cutoff_utc",
            ],
        ]
        .sort_values("delivery_start_utc")
        .reset_index(drop=True)
    )
    return selected


def aggregate_wind_outturn(raw_outturn: pd.DataFrame) -> pd.DataFrame:
    """Average half-hourly FUELHH wind readings into UTC delivery hours."""
    _require_columns(
        raw_outturn,
        {"publishTime", "startTime", "fuelType", "generation"},
        "FUELHH data",
    )
    outturn = raw_outturn.copy()
    outturn = outturn[outturn["fuelType"].astype(str).str.upper().eq("WIND")]
    outturn["outturn_published_at_utc"] = pd.to_datetime(
        outturn["publishTime"], utc=True, errors="coerce"
    )
    outturn["interval_start_utc"] = pd.to_datetime(
        outturn["startTime"], utc=True, errors="coerce"
    )
    outturn["wind_actual_mw"] = pd.to_numeric(
        outturn["generation"], errors="coerce"
    )
    outturn = outturn.dropna(
        subset=["interval_start_utc", "wind_actual_mw"]
    ).sort_values("outturn_published_at_utc")
    outturn = outturn.drop_duplicates("interval_start_utc", keep="last")
    outturn["delivery_start_utc"] = outturn["interval_start_utc"].dt.floor("h")

    return (
        outturn.groupby("delivery_start_utc", as_index=False)
        .agg(
            wind_actual_mw=("wind_actual_mw", "mean"),
            half_hours_observed=("wind_actual_mw", "size"),
        )
        .sort_values("delivery_start_utc")
        .reset_index(drop=True)
    )


def aggregate_demand_outturn(raw_demand: pd.DataFrame) -> pd.DataFrame:
    """Average half-hourly INDO national demand into UTC delivery hours."""
    _require_columns(
        raw_demand,
        {"publishTime", "startTime", "demand"},
        "INDO data",
    )
    demand = raw_demand.copy()
    demand["demand_published_at_utc"] = pd.to_datetime(
        demand["publishTime"], utc=True, errors="coerce"
    )
    demand["interval_start_utc"] = pd.to_datetime(
        demand["startTime"], utc=True, errors="coerce"
    )
    demand["demand_actual_mw"] = pd.to_numeric(demand["demand"], errors="coerce")
    demand = demand.dropna(
        subset=["interval_start_utc", "demand_actual_mw"]
    ).sort_values("demand_published_at_utc")
    demand = demand.drop_duplicates("interval_start_utc", keep="last")
    demand["delivery_start_utc"] = demand["interval_start_utc"].dt.floor("h")

    return (
        demand.groupby("delivery_start_utc", as_index=False)
        .agg(
            demand_actual_mw=("demand_actual_mw", "mean"),
            demand_half_hours_observed=("demand_actual_mw", "size"),
        )
        .sort_values("delivery_start_utc")
        .reset_index(drop=True)
    )


def clean_prices(raw_prices: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        raw_prices,
        {"delivery_start_utc", "price_gbp_mwh"},
        "N2EX price data",
    )
    prices = raw_prices.copy()
    prices["delivery_start_utc"] = pd.to_datetime(
        prices["delivery_start_utc"], utc=True, errors="coerce"
    )
    if "delivery_end_utc" in prices:
        prices["delivery_end_utc"] = pd.to_datetime(
            prices["delivery_end_utc"], utc=True, errors="coerce"
        )
    prices["price_gbp_mwh"] = pd.to_numeric(
        prices["price_gbp_mwh"], errors="coerce"
    )
    if "market_delivery_date" in prices:
        prices["market_delivery_date"] = pd.to_datetime(
            prices["market_delivery_date"], errors="coerce"
        ).dt.date
    prices = prices.dropna(subset=["delivery_start_utc", "price_gbp_mwh"])
    return (
        prices.sort_values("delivery_start_utc")
        .drop_duplicates("delivery_start_utc", keep="last")
        .reset_index(drop=True)
    )


def build_analysis_dataset(
    raw_forecasts: pd.DataFrame,
    raw_outturn: pd.DataFrame,
    raw_demand: pd.DataFrame,
    raw_prices: pd.DataFrame,
) -> pd.DataFrame:
    """Return complete hourly rows present in all four upstream datasets."""
    forecast = select_gate_forecast(raw_forecasts)
    actual = aggregate_wind_outturn(raw_outturn)
    demand = aggregate_demand_outturn(raw_demand)
    prices = clean_prices(raw_prices)

    merged = (
        prices.merge(actual, on="delivery_start_utc", how="inner")
        .merge(demand, on="delivery_start_utc", how="inner")
        .merge(forecast, on="delivery_start_utc", how="inner")
    )
    merged["delivery_start_local"] = merged["delivery_start_utc"].dt.tz_convert(
        LONDON
    )
    merged["calendar_date_local"] = merged["delivery_start_local"].dt.date
    if "market_delivery_date" not in merged:
        merged["market_delivery_date"] = (
            merged["delivery_start_local"] + pd.Timedelta(hours=1)
        ).dt.date
    merged["delivery_hour_local"] = merged["delivery_start_local"].dt.strftime(
        "%H:%M %Z"
    )
    merged["wind_actual_gw"] = merged["wind_actual_mw"] / 1000
    merged["wind_forecast_gw"] = merged["wind_forecast_mw"] / 1000
    merged["demand_actual_gw"] = merged["demand_actual_mw"] / 1000
    merged["residual_demand_mw"] = (
        merged["demand_actual_mw"] - merged["wind_actual_mw"]
    )
    merged["residual_demand_gw"] = merged["residual_demand_mw"] / 1000
    merged["forecast_error_mw"] = (
        merged["wind_actual_mw"] - merged["wind_forecast_mw"]
    )
    merged["forecast_error_gw"] = merged["forecast_error_mw"] / 1000
    merged["forecast_age_hours"] = (
        merged["delivery_start_utc"] - merged["forecast_published_at_utc"]
    ).dt.total_seconds() / 3600

    numeric = [
        "price_gbp_mwh",
        "wind_actual_mw",
        "wind_forecast_mw",
        "demand_actual_mw",
        "residual_demand_mw",
        "forecast_error_mw",
    ]
    merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=numeric)
    return merged.sort_values("delivery_start_utc").reset_index(drop=True)
