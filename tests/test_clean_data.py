from __future__ import annotations

import unittest

import pandas as pd

from src.clean_data import (
    aggregate_demand_outturn,
    aggregate_wind_outturn,
    build_analysis_dataset,
    select_gate_forecast,
)


class CleaningTests(unittest.TestCase):
    def test_selects_latest_publication_before_summer_gate(self) -> None:
        raw = pd.DataFrame(
            {
                "publishTime": [
                    "2026-07-19T08:30:00Z",
                    "2026-07-19T08:49:00Z",
                    "2026-07-19T08:51:00Z",
                ],
                "startTime": ["2026-07-19T22:00:00Z"] * 3,
                "generation": [1000, 1100, 1200],
            }
        )
        selected = select_gate_forecast(raw)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected.loc[0, "wind_forecast_mw"], 1100)

    def test_selects_latest_publication_before_winter_gate(self) -> None:
        raw = pd.DataFrame(
            {
                "publishTime": [
                    "2026-01-19T09:30:00Z",
                    "2026-01-19T09:49:00Z",
                    "2026-01-19T09:51:00Z",
                ],
                "startTime": ["2026-01-19T23:00:00Z"] * 3,
                "generation": [1000, 1100, 1200],
            }
        )
        selected = select_gate_forecast(raw)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected.loc[0, "wind_forecast_mw"], 1100)

    def test_aggregates_two_half_hours_by_utc_start(self) -> None:
        raw = pd.DataFrame(
            {
                "publishTime": ["2026-07-20T00:30:00Z", "2026-07-20T01:00:00Z"],
                "startTime": ["2026-07-20T00:00:00Z", "2026-07-20T00:30:00Z"],
                "fuelType": ["WIND", "WIND"],
                "generation": [3000, 4000],
            }
        )
        result = aggregate_wind_outturn(raw)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "wind_actual_mw"], 3500)
        self.assertEqual(result.loc[0, "half_hours_observed"], 2)

    def test_aggregates_demand_and_builds_residual_demand(self) -> None:
        raw = pd.DataFrame(
            {
                "publishTime": ["2026-07-20T00:30:00Z", "2026-07-20T01:00:00Z"],
                "startTime": ["2026-07-20T00:00:00Z", "2026-07-20T00:30:00Z"],
                "demand": [30000, 32000],
            }
        )
        result = aggregate_demand_outturn(raw)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "demand_actual_mw"], 31000)
        self.assertEqual(result.loc[0, "demand_half_hours_observed"], 2)

    def test_builds_on_timestamps_not_settlement_period_numbers(self) -> None:
        forecasts = pd.DataFrame(
            {
                "publishTime": ["2026-03-28T08:30:00Z"],
                "startTime": ["2026-03-28T23:00:00Z"],
                "generation": [2000],
            }
        )
        actual = pd.DataFrame(
            {
                "publishTime": ["2026-03-28T23:30:00Z", "2026-03-29T00:00:00Z"],
                "startTime": ["2026-03-28T23:00:00Z", "2026-03-28T23:30:00Z"],
                "fuelType": ["WIND", "WIND"],
                "generation": [2400, 2600],
            }
        )
        prices = pd.DataFrame(
            {
                "market_delivery_date": ["2026-03-29"],
                "delivery_start_utc": ["2026-03-28T23:00:00Z"],
                "delivery_end_utc": ["2026-03-29T00:00:00Z"],
                "price_gbp_mwh": [75],
            }
        )
        demand = pd.DataFrame(
            {
                "publishTime": ["2026-03-28T23:30:00Z", "2026-03-29T00:00:00Z"],
                "startTime": ["2026-03-28T23:00:00Z", "2026-03-28T23:30:00Z"],
                "demand": [30000, 32000],
            }
        )
        result = build_analysis_dataset(forecasts, actual, demand, prices)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "wind_actual_mw"], 2500)
        self.assertEqual(result.loc[0, "forecast_error_gw"], 0.5)
        self.assertEqual(result.loc[0, "residual_demand_gw"], 28.5)


if __name__ == "__main__":
    unittest.main()
