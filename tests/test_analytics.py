from __future__ import annotations

import unittest

import pandas as pd

from src.analytics import (
    analyze_forecast_error_impact,
    run_price_residual_demand_day_fe_regression,
    run_price_residual_demand_regression,
    run_price_wind_regression,
    summarize_forecast_accuracy,
    takeaway,
)


class AnalyticsTests(unittest.TestCase):
    def test_linear_regression(self) -> None:
        frame = pd.DataFrame(
            {"wind_actual_mw": [1000, 2000, 3000], "price_gbp_mwh": [90, 80, 70]}
        )
        result = run_price_wind_regression(frame)
        self.assertAlmostEqual(result.slope_per_gw, -10)
        self.assertAlmostEqual(result.r_squared, 1)

    def test_forecast_error_group_difference(self) -> None:
        frame = pd.DataFrame(
            {
                "forecast_error_gw": [2.5, 3.0, 0.5, -1.0],
                "price_gbp_mwh": [40, 50, 80, 70],
            }
        )
        result = analyze_forecast_error_impact(frame, 2.0)
        self.assertEqual(result.event_sample_size, 2)
        self.assertAlmostEqual(result.difference_gbp_mwh, -30)
        self.assertIn("lower", takeaway(result))

    def test_residual_demand_regression(self) -> None:
        frame = pd.DataFrame(
            {
                "residual_demand_mw": [10000, 20000, 30000],
                "price_gbp_mwh": [50, 70, 90],
            }
        )
        result = run_price_residual_demand_regression(frame)
        self.assertAlmostEqual(result.slope_per_gw, 2)
        self.assertAlmostEqual(result.r_squared, 1)

    def test_day_fixed_effects_remove_daily_price_levels(self) -> None:
        frame = pd.DataFrame(
            {
                "market_delivery_date": [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-02",
                ],
                "residual_demand_mw": [10000, 20000, 20000, 30000],
                "price_gbp_mwh": [50, 70, 100, 120],
            }
        )
        result = run_price_residual_demand_day_fe_regression(frame)
        self.assertAlmostEqual(result.slope_per_gw, 2)
        self.assertAlmostEqual(result.r_squared, 1)
        self.assertEqual(result.cluster_count, 2)

    def test_forecast_accuracy(self) -> None:
        frame = pd.DataFrame({"forecast_error_gw": [-1.0, 0.0, 1.0, 3.0]})
        result = summarize_forecast_accuracy(frame, 2.0)
        self.assertAlmostEqual(result.mae_gw, 1.25)
        self.assertAlmostEqual(result.rmse_gw, (11 / 4) ** 0.5)
        self.assertAlmostEqual(result.bias_gw, 0.75)
        self.assertEqual(result.large_positive_miss_count, 1)
        self.assertAlmostEqual(result.large_positive_miss_rate, 0.25)


if __name__ == "__main__":
    unittest.main()
