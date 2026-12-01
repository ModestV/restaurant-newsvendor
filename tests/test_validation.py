import unittest

import numpy as np
import pandas as pd

from experiments.validation import (
    backtest, design, fit_predict, open_rows, rank_dependence, simulate_yaz,
)


def panel():
    dates = pd.date_range("2020-01-01", periods=100)
    series = np.arange(100)
    return pd.DataFrame(dict(
        store_id="a", product_id="b", date=dates, sales_qty=5 + series % 7 + series // 10,
        temp_c=10 + series % 5, is_closed=0, split=np.where(series < 80, "train", "test"),
    ))


class ValidationTests(unittest.TestCase):
    def test_features_use_previous_calendar_days_only(self):
        source = panel()
        cutoff = source["date"].iloc[80]
        x, _ = design(source)
        altered = source.copy()
        altered.loc[altered["date"].ge(cutoff), ["sales_qty", "temp_c"]] = 9999
        other, _ = design(altered)
        pd.testing.assert_frame_equal(x.loc[:cutoff], other.loc[:cutoff])
        self.assertEqual(x.loc[cutoff, "prev_temp_c"], source.loc[79, "temp_c"])
        self.assertEqual(x.loc[cutoff, "lag7"], source.loc[73, "sales_qty"])

    def test_fill_uses_training_median_and_ignores_unseen_features(self):
        dates = pd.date_range("2020-01-01", periods=6)
        x = pd.DataFrame({"value": [1, 2, 3, np.nan, np.nan, 99],
                          "test_only": [np.nan] * 4 + [4, 5]}, index=dates)
        forecast = fit_predict(x, {"weather": list(x)}, ("weather",), dates[:4],
                               dates[4:], [2, 4, 6, 4], .5)
        self.assertAlmostEqual(forecast[0], 4)
        self.assertAlmostEqual(forecast[1], 198)

    def test_outer_test_cannot_change_its_model_selection(self):
        original = panel()
        _, _, before = backtest(original, "yaz")
        altered = original.copy()
        altered.loc[altered["date"].ge(altered["date"].iloc[65]), "sales_qty"] = 100
        predictions, _, after = backtest(altered, "yaz")
        pd.testing.assert_frame_equal(before.query("window == 'w1'"), after.query("window == 'w1'"))
        sizes = predictions.groupby(["window", "under", "over", "method"]).size().unstack()
        self.assertTrue(sizes.nunique(axis=1).eq(1).all())

    def test_simulation_stock_targets_and_training_only_calibration(self):
        source = panel()
        cutoff = source["date"].iloc[80]
        states, outcomes, calibration = simulate_yaz(source, cutoff)
        self.assertTrue((states["S"] == states[["D", "Q"]].min(axis=1)).all())
        self.assertTrue((states["unmet_demand"] == (states["D"] - states["Q"]).clip(lower=0)).all())
        self.assertTrue((states["unused_stock"] == (states["Q"] - states["D"]).clip(lower=0)).all())
        self.assertFalse(states.loc[states["level"].eq(100), "censored"].any())
        training = open_rows(source).set_index("date").loc[lambda d: d.index < cutoff]
        self.assertTrue(calibration["rho"].eq(rank_dependence(training)).all())
        comparison = outcomes.query("level == 100").pivot(
            index=["regime", "seed", "product_id", "date", "under", "over", "method"],
            columns="train_target", values="loss",
        )
        np.testing.assert_array_equal(comparison["D"], comparison["S"])


if __name__ == "__main__":
    unittest.main()
