import unittest

import numpy as np
import pandas as pd

from experiments.run import empirical_quantile, evaluate, features, simulate, summarize


class ExperimentTests(unittest.TestCase):
    def test_empirical_quantile_minimizes_asymmetric_loss(self):
        demand = np.arange(1, 6)
        quantity = empirical_quantile(demand, 1 / 3)
        losses = [np.mean(2 * np.maximum(q - demand, 0) + np.maximum(demand - q, 0))
                  for q in demand]
        self.assertEqual(quantity, demand[np.argmin(losses)])

    def test_features_use_only_observations_before_forecast_date(self):
        frame = simulate(8, "persistent", 7, dishes=1)
        forecast_date = frame.loc[60, "date"]
        original, _ = features(frame)
        frame.loc[frame["date"] >= forecast_date, "sales"] = 100
        modified, _ = features(frame)
        columns = ["lag1", "lag7", "mean7", "mean28"]
        pd.testing.assert_series_equal(
            original.loc[forecast_date, columns], modified.loc[forecast_date, columns]
        )

    def test_common_latent_demand_across_censoring_levels(self):
        full = simulate(5, "weekly", np.inf, dishes=1)
        mild = simulate(5, "weekly", 7, dishes=1)
        severe = simulate(5, "weekly", 1, dishes=1)
        pd.testing.assert_series_equal(full["demand"], severe["demand"])
        pd.testing.assert_series_equal(full["demand"], mild["demand"])
        self.assertTrue((severe["sales"] <= mild["sales"]).all())
        self.assertTrue((mild["sales"] <= full["sales"]).all())
        self.assertTrue((severe["sales"] < full["sales"]).any())

    def test_scoring_uses_corresponding_target_and_costs(self):
        frame = simulate(11, "persistent", 1, dishes=1, days=90)
        cutoff = frame.loc[60, "date"]
        forecasts = pd.concat(evaluate(frame, cutoff, include_oracle=True), ignore_index=True)
        for target in ["sales", "demand"]:
            result = forecasts.query(
                "target == @target and cost == 'overage' and method == 'full_regression'"
            )
            self.assertEqual(len(result), 30)
            error = result["quantity"].to_numpy() - frame[target].to_numpy()[60:]
            np.testing.assert_array_equal(result["loss"],
                                          2 * np.maximum(error, 0) + np.maximum(-error, 0))

    def test_reference_has_zero_paired_delta_and_interval(self):
        frame = simulate(8, "weekly", np.inf, dishes=1, days=90).drop(columns="demand")
        scored = pd.concat(evaluate(frame, frame.loc[60, "date"]), ignore_index=True)
        result = summarize(scored.assign(regime="observed", censoring="unknown"), False)
        reference = result.query("method == 'historical_quantile'")
        np.testing.assert_array_equal(reference["delta_vs_historical_quantile"], 0)
        np.testing.assert_array_equal(reference["ci_low_vs_historical_quantile"], 0)
        np.testing.assert_array_equal(reference["ci_high_vs_historical_quantile"], 0)


if __name__ == "__main__":
    unittest.main()
