"""Synthetic IMRP releases exercise the strict path without asserting real publication times."""

import unittest

import pandas as pd

from src import ml


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = ml.load_dataset()
        cls.prices = cls.frame[["delivery_start_utc", "price_gbp_mwh"]].copy()
        cls.prices["published_at_utc"] = cls.frame.forecast_cutoff_utc + pd.Timedelta(hours=1)

    def test_missing_wind_timestamp(self):
        bad = self.frame.copy()
        bad.loc[0, "forecast_published_at_utc"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "wind publication"):
            ml.validate_dataset(bad)

    def test_missing_release_never_falls_back_to_final_price(self):
        with self.assertRaisesRegex(ValueError, "Missing price"):
            ml.build_features(self.frame, self.prices.iloc[1:])

    def test_revisions_and_refit(self):
        # A revision arrives between the two lag cutoffs.
        revision = self.prices.iloc[[500]].copy()
        revision["published_at_utc"] += pd.Timedelta(days=3)
        revision["price_gbp_mwh"] = -500
        prices = pd.concat([self.prices, revision]).sort_values("published_at_utc")
        features = ml.build_features(self.frame, prices)
        self.assertEqual(features.loc[524, "price_lag_1d"], self.prices.loc[500, "price_gbp_mwh"])
        self.assertEqual(features.loc[668, "price_lag_7d"], -500)
        fit = features[features.market_delivery_date >= ml.FIT_START]
        for name in ("price_lag_1d", "price_lag_7d", "demand_lag_2d_gw"):
            self.assertTrue((fit[name + "_published_at_utc"] <= fit.gate_cutoff_utc).all())
        fold = ml.make_folds(features)[0]
        result = ml.run_fold(features, fold, prices)
        self.assertTrue((result.latest_training_release_utc <= fold.refit_cutoff_utc).all())
        # Alter final historical labels. Neither regression nor classification
        # may consume them when fitting from the release archive.
        features["price_gbp_mwh"] = 999
        features["is_negative"] = False
        rerun = ml.run_fold(features, fold, prices)
        cols = ["pred_linear", "pred_fixed_effects", "pred_gbm", "q50", "prob_negative_logistic"]
        pd.testing.assert_frame_equal(result[cols], rerun[cols])
