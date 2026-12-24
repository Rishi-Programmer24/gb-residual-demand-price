from __future__ import annotations

from datetime import date, timedelta
import json
import unittest

import numpy as np
import pandas as pd

from src import ml


class MlTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = ml.load_dataset()
        cls.features = ml.build_features(cls.frame)
        cls.folds = ml.make_folds(cls.features)

    def row(self, day: date, local_hour: int) -> pd.DataFrame:
        f = self.features
        return f[(f["market_delivery_date"] == day) & (f["local_hour"] == local_hour)]


class GateAndKeyTests(MlTestBase):
    def test_gate_is_0950_london_on_previous_day(self) -> None:
        cases = {
            date(2025, 1, 15): "2025-01-14 09:50+00:00",  # GMT
            date(2025, 7, 15): "2025-07-14 08:50+00:00",  # BST
            date(2025, 3, 30): "2025-03-29 09:50+00:00",  # D-1 still GMT
            date(2025, 3, 31): "2025-03-30 08:50+00:00",  # D-1 already BST
            date(2025, 10, 26): "2025-10-25 08:50+00:00",  # D-1 still BST
            date(2025, 10, 27): "2025-10-26 09:50+00:00",  # D-1 back to GMT
        }
        for day, expected in cases.items():
            self.assertEqual(ml.gate_cutoff_utc(day), pd.Timestamp(expected))

    def test_unique_utc_keys_and_counts(self) -> None:
        self.assertEqual(len(self.features), 17_472)
        self.assertFalse(self.features["delivery_start_utc"].duplicated().any())

    def test_wind_forecasts_issued_by_gate(self) -> None:
        self.assertTrue(
            (self.features["forecast_published_at_utc"] <= self.features["gate_cutoff_utc"]).all()
        )

    def test_duplicate_key_is_rejected(self) -> None:
        broken = pd.concat([self.frame, self.frame.iloc[[100]]]).sort_values("delivery_start_utc")
        with self.assertRaises(ValueError):
            ml.build_features(broken)

    def test_gap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ml.build_features(self.frame.drop(index=500))


class LagProvenanceTests(MlTestBase):
    def test_lag_sources_are_before_the_gate(self) -> None:
        f = self.features
        day = f["market_delivery_date"]
        self.assertTrue((f["price_lag_1d_source_date"] == day - timedelta(days=1)).all())
        self.assertTrue((f["price_lag_7d_source_date"] == day - timedelta(days=7)).all())
        self.assertTrue((f["demand_lag_2d_gw_source_date"] == day - timedelta(days=2)).all())

    def test_regular_lag_values(self) -> None:
        target = self.row(date(2025, 6, 10), 18).iloc[0]
        price_source = self.row(date(2025, 6, 9), 18).iloc[0]
        week_source = self.row(date(2025, 6, 3), 18).iloc[0]
        demand_source = self.frame[
            self.frame["delivery_start_utc"] == pd.Timestamp("2025-06-08 17:00Z")
        ].iloc[0]
        self.assertAlmostEqual(target["price_lag_1d"], price_source["price_gbp_mwh"])
        self.assertAlmostEqual(target["price_lag_7d"], week_source["price_gbp_mwh"])
        self.assertAlmostEqual(target["demand_lag_2d_gw"], demand_source["demand_actual_gw"])

    def test_first_week_has_no_lag_history(self) -> None:
        early = self.features[self.features["market_delivery_date"] < ml.FIT_START]
        self.assertTrue(early["price_lag_7d"].isna().all())
        fit = self.features[self.features["market_delivery_date"] >= ml.FIT_START]
        self.assertFalse(fit[ml.GBM_FEATURES].isna().any().any())


class ClockChangeTests(MlTestBase):
    def test_day_lengths(self) -> None:
        sizes = self.features.groupby("market_delivery_date").size()
        for day in (date(2024, 10, 27), date(2025, 10, 26)):
            self.assertEqual(sizes[day], 25)
        for day in (date(2025, 3, 30), date(2026, 3, 29)):
            self.assertEqual(sizes[day], 23)

    def test_repeated_autumn_source_hour_is_averaged(self) -> None:
        for source in (date(2024, 10, 27), date(2025, 10, 26)):
            repeated = self.row(source, 1)["price_gbp_mwh"]
            self.assertEqual(len(repeated), 2)
            target = self.row(source + timedelta(days=1), 1).iloc[0]
            self.assertAlmostEqual(target["price_lag_1d"], repeated.mean())
            self.assertFalse(target["price_lag_1d_substituted"])

    def test_autumn_target_hours_stay_distinct(self) -> None:
        for day in (date(2024, 10, 27), date(2025, 10, 26)):
            rows = self.row(day, 1)
            self.assertEqual(rows["delivery_start_utc"].nunique(), 2)

    def test_missing_spring_source_hour_uses_midnight_and_is_flagged(self) -> None:
        for source in (date(2025, 3, 30), date(2026, 3, 29)):
            self.assertTrue(self.row(source, 1).empty)
            midnight = self.row(source, 0).iloc[0]
            target = self.row(source + timedelta(days=1), 1).iloc[0]
            self.assertAlmostEqual(target["price_lag_1d"], midnight["price_gbp_mwh"])
            self.assertTrue(target["price_lag_1d_substituted"])
        flagged = self.features["price_lag_1d_substituted"].astype(bool)
        self.assertEqual(int(flagged.sum()), 2)


class FoldTests(MlTestBase):
    def test_fold_boundaries(self) -> None:
        self.assertEqual(len(self.folds), 18)
        self.assertEqual(self.folds[0].test_start, date(2025, 2, 1))
        self.assertEqual(self.folds[-1].test_end, date(2026, 7, 19))
        for previous, current in zip(self.folds, self.folds[1:]):
            self.assertEqual(previous.test_end + timedelta(days=1), current.test_start)
        for fold in self.folds:
            self.assertEqual(fold.train_end + timedelta(days=1), fold.test_start)
            self.assertEqual(fold.refit_cutoff_utc, ml.gate_cutoff_utc(fold.test_start))
            train, test = ml._split(self.features, fold)
            self.assertLess(train["market_delivery_date"].max(), test["market_delivery_date"].min())

    def test_expected_test_size(self) -> None:
        total = sum(len(ml._split(self.features, fold)[1]) for fold in self.folds)
        self.assertEqual(total, 12_815)

    def test_persistence_benchmarks_reproduce(self) -> None:
        test = self.features[self.features["market_delivery_date"] >= ml.TEST_START]
        for column, mae, rmse in (("price_lag_1d", 16.71, 26.88), ("price_lag_7d", 21.24, 32.00)):
            error = test["price_gbp_mwh"] - test[column]
            self.assertAlmostEqual(error.abs().mean(), mae, places=2)
            self.assertAlmostEqual(np.sqrt((error**2).mean()), rmse, places=2)


class ModelTests(MlTestBase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.first = ml.run_fold(cls.features, cls.folds[0])

    def test_quantiles_are_ordered(self) -> None:
        self.assertTrue((self.first["q10"] <= self.first["q50"]).all())
        self.assertTrue((self.first["q50"] <= self.first["q90"]).all())

    def test_probabilities_are_valid(self) -> None:
        for column in ("prob_negative_logistic", "prob_negative_gbm"):
            values = self.first[column]
            self.assertTrue(values.between(0, 1).all())

    def test_no_missing_predictions(self) -> None:
        columns = [c for c in self.first if c.startswith(("pred_", "q", "prob_"))]
        self.assertFalse(self.first[columns].isna().any().any())

    def test_changing_the_future_leaves_earlier_predictions_unchanged(self) -> None:
        cutoff = self.folds[1].test_start
        perturbed = self.frame.copy()
        future = perturbed["market_delivery_date"] >= cutoff
        rng = np.random.default_rng(1)
        for column in ("price_gbp_mwh", "demand_actual_gw", "wind_actual_gw"):
            perturbed.loc[future, column] = rng.normal(500, 200, future.sum())
        features = ml.build_features(perturbed)
        before = self.features[self.features["market_delivery_date"] <= cutoff]
        after = features[features["market_delivery_date"] <= cutoff]
        pd.testing.assert_frame_equal(
            before[ml.GBM_FEATURES].reset_index(drop=True),
            after[ml.GBM_FEATURES].reset_index(drop=True),
        )
        rerun = ml.run_fold(features, self.folds[0])
        prediction_columns = [c for c in self.first if c.startswith(("pred_", "q", "prob_"))]
        pd.testing.assert_frame_equal(
            self.first[prediction_columns].reset_index(drop=True),
            rerun[prediction_columns].reset_index(drop=True),
        )


class SavedOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = json.loads(ml.METRICS_PATH.read_text(encoding="utf-8"))
        cls.predictions = pd.read_csv(ml.PREDICTIONS_PATH)

    def test_outputs_match_committed_csv(self) -> None:
        self.assertEqual(self.metrics["source_csv_sha256"], ml.file_sha256(ml.DATA_PATH))

    def test_saved_counts(self) -> None:
        self.assertEqual(self.metrics["evaluation"]["folds"], 18)
        self.assertEqual(self.metrics["evaluation"]["predictions_per_model"], 12_815)
        self.assertEqual(len(self.predictions), 12_815)
        self.assertEqual(self.metrics["classifier"]["test_events"], 219)
        self.assertFalse(self.predictions["delivery_start_utc"].duplicated().any())

    def test_saved_quantiles_and_probabilities(self) -> None:
        p = self.predictions
        self.assertTrue(((p["q10"] <= p["q50"]) & (p["q50"] <= p["q90"])).all())
        for column in ("prob_negative_logistic", "prob_negative_gbm"):
            self.assertTrue(p[column].between(0, 1).all())

    def test_readme_matches_saved_metrics(self) -> None:
        readme = " ".join((ml.PROJECT_ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").split())
        m = self.metrics
        facts = [f"| {m['point'][name]['mae']:.2f} |" for name in ml.POINT_MODELS]
        wind = m["wind_ablation"]["wind_value"]
        facts += [
            f"£{abs(m['comparisons']['gbm_vs_persistence_1d']['difference_gbp_mwh']):.2f}/MWh",
            f"£{m['wind_ablation']['without_wind_mae']:.2f}/MWh",
            f"£{wind['difference_gbp_mwh']:.2f} (95% CI £{wind['ci_low']:.2f} to £{wind['ci_high']:.2f})",
            f"{m['quantile']['coverage_p10_p90']:.1%}",
            f"£{m['quantile']['mean_width_gbp_mwh']:.2f}/MWh",
            f"{m['classifier']['models']['logistic']['average_precision']:.3f}",
            f"{m['classifier']['models']['gbm']['average_precision']:.3f}",
            f"{m['months_gbm_beats_yesterday']} of {m['months']} test months",
        ]
        missing = [fact for fact in facts if fact not in readme]
        self.assertEqual(missing, [])

    def test_zero_event_months_mark_undefined_scores(self) -> None:
        rows = self.metrics["classifier_monthly"]
        empty = [row for row in rows if row["events"] == 0]
        self.assertEqual(len(empty), 6)
        for row in empty:
            for model in ml.CLASSIFIERS:
                self.assertIsNone(row[f"{model}_average_precision"])
                self.assertIsNone(row[f"{model}_recall"])
                self.assertIsNotNone(row[f"{model}_brier"])
        for row in rows:
            for model in ml.CLASSIFIERS:
                if row[f"{model}_alerts"] == 0:
                    self.assertIsNone(row[f"{model}_precision"])


if __name__ == "__main__":
    unittest.main()
