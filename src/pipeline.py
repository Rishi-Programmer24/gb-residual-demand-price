"""Command-line runner for the keyless public-data pipeline."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.analytics import (
    analyze_forecast_error_impact,
    merit_order_takeaway,
    run_price_residual_demand_day_fe_regression,
    run_price_residual_demand_regression,
    run_price_wind_regression,
    summarize_forecast_accuracy,
    takeaway,
)
from src.clean_data import build_analysis_dataset
from src.fetch_elexon import (
    fetch_demand_outturn,
    fetch_wind_forecasts,
    fetch_wind_outturn,
)
from src.fetch_imrp import fetch_imrp_prices
from src.fetch_n2ex import fetch_n2ex_prices
from src.http import build_session


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "merged_clean.csv"


def _progress(done: int, total: int, delivery_day: date) -> None:
    if done == 1 or done == total or done % 10 == 0:
        print(f"  Nord Pool {done:>3}/{total}: {delivery_day.isoformat()}")


def run_pipeline(
    start_date: date,
    end_date: date,
    output: Path,
    price_source: str = "imrp",
) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError("start date must be on or before end date")
    session = build_session()

    print("Fetching Elexon WINDFOR publications (no API key)...")
    forecasts = fetch_wind_forecasts(start_date, end_date, session=session)
    print(f"  {len(forecasts):,} raw forecast rows")

    print("Fetching Elexon FUELHH wind outturn (no API key)...")
    # The day-ahead product's first hour begins at 23:00 GB time on the prior
    # calendar date, so include one preceding FUELHH settlement date.
    outturn = fetch_wind_outturn(
        start_date - timedelta(days=1), end_date, session=session
    )
    print(f"  {len(outturn):,} raw outturn rows")

    print("Fetching Elexon INDO national demand (no API key)...")
    demand = fetch_demand_outturn(start_date, end_date, session=session)
    print(f"  {len(demand):,} raw demand rows")

    if price_source == "n2ex":
        print("Fetching Nord Pool public N2EX prices (no API key)...")
        prices = fetch_n2ex_prices(
            start_date,
            end_date,
            session=session,
            progress=_progress,
        )
    elif price_source == "imrp":
        print("Fetching LCCC public GB IMRP day-ahead prices (no API key)...")
        prices = fetch_imrp_prices(start_date, end_date, session=session)
    else:
        raise ValueError("price_source must be 'imrp' or 'n2ex'")
    print(f"  {len(prices):,} raw price rows")

    print("Selecting the last forecast before the 09:50 GB gate and joining UTC hours...")
    merged = build_analysis_dataset(forecasts, outturn, demand, prices)
    if merged.empty:
        raise RuntimeError("The upstream datasets had no overlapping complete hours")

    output.parent.mkdir(parents=True, exist_ok=True)
    serialised = merged.copy()
    for column in ("calendar_date_local", "market_delivery_date"):
        serialised[column] = serialised[column].astype(str)
    serialised.to_csv(output, index=False)

    wind_regression = run_price_wind_regression(merged)
    residual_regression = run_price_residual_demand_regression(merged)
    day_fe_regression = run_price_residual_demand_day_fe_regression(merged)
    accuracy = summarize_forecast_accuracy(merged, 2.0)
    print(f"Saved {len(merged):,} aligned hourly rows to {output}")
    print(
        f"Wind-only OLS: £{wind_regression.slope_per_gw:.2f}/MWh per GW; "
        f"R²={wind_regression.r_squared:.3f}"
    )
    print(merit_order_takeaway(residual_regression, day_fe_regression))
    print(
        f"Pooled residual-demand OLS: £{residual_regression.slope_per_gw:.2f} "
        f"(clustered SE {residual_regression.standard_error_per_gw:.2f}); "
        f"R²={residual_regression.r_squared:.3f}"
    )
    print(
        f"Day-FE residual-demand OLS: £{day_fe_regression.slope_per_gw:.2f} "
        f"(clustered SE {day_fe_regression.standard_error_per_gw:.2f}); "
        f"within R²={day_fe_regression.r_squared:.3f}"
    )
    print(
        f"Wind forecast MAE={accuracy.mae_gw:.2f} GW; "
        f"RMSE={accuracy.rmse_gw:.2f} GW; bias={accuracy.bias_gw:+.2f} GW"
    )
    try:
        impact = analyze_forecast_error_impact(merged, 2.0)
    except ValueError as exc:
        print(f"2 GW event comparison unavailable: {exc}")
    else:
        print(takeaway(impact))
    return merged


def parse_args() -> argparse.Namespace:
    default_end = date.today() - timedelta(days=1)
    default_start = default_end - timedelta(days=729)
    parser = argparse.ArgumentParser(
        description="Build the keyless GB wind and day-ahead analysis dataset."
    )
    parser.add_argument("--start", type=date.fromisoformat, default=default_start)
    parser.add_argument("--end", type=date.fromisoformat, default=default_end)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--price-source",
        choices=("imrp", "n2ex"),
        default="imrp",
        help=(
            "imrp gives long OGL history; n2ex gives the exact recent Nord Pool "
            "curve from its public rolling window"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.start, args.end, args.output, args.price_source)
