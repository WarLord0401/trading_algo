import unittest

import numpy as np
import pandas as pd

from v1.data import FEATURES, build_examples
from v1.evaluation import split_fold


class TemporalContractTests(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2025-01-01", periods=80, name="date")
        close = np.linspace(100, 120, len(self.calendar))
        self.prices = pd.DataFrame({
            "ticker": "EXAMPLE", "cohort": "equity", "date": self.calendar,
            "open": close, "high": close + 1, "low": close - 1, "close": close,
            "volume": 1_000,
        })

    def test_missing_bar_does_not_extend_fifth_session_target(self):
        reference, missing_target = self.calendar[65], self.calendar[70]
        prices = self.prices[self.prices["date"].ne(missing_target)]
        row = build_examples(prices, self.calendar, 5).set_index("date").loc[reference]
        self.assertEqual(row["target_date"], missing_target)
        self.assertTrue(pd.isna(row["up"]))

    def test_zero_volume_close_is_not_a_realized_target(self):
        reference, target = self.calendar[65], self.calendar[70]
        self.prices.loc[self.prices["date"].eq(target), "volume"] = 0
        row = build_examples(self.prices, self.calendar, 5).set_index("date").loc[reference]
        self.assertEqual(row["target_date"], target)
        self.assertTrue(pd.isna(row["up"]))

    def test_future_prices_change_target_but_leave_features_unchanged(self):
        reference, target = self.calendar[65], self.calendar[70]
        original = build_examples(self.prices, self.calendar, 5).set_index("date").loc[reference]
        amended = self.prices.copy()
        amended.loc[amended["date"].eq(target), "close"] = original["reference_close"]
        updated = build_examples(amended, self.calendar, 5).set_index("date").loc[reference]
        self.assertEqual(original["target_date"], target)
        self.assertTrue(original["up"])
        self.assertFalse(updated["up"])
        self.assertEqual(updated["forward_return"], 0)
        pd.testing.assert_series_equal(original[list(FEATURES)], updated[list(FEATURES)])

    def test_purge_checks_outcome_dates_at_all_partition_boundaries(self):
        rows = pd.DataFrame({
            "date": pd.to_datetime([
                "2025-06-24", "2025-06-30", "2025-07-01", "2025-12-31",
                "2026-01-01", "2026-12-29",
            ]),
            "target_date": pd.to_datetime([
                "2025-06-30", "2025-07-07", "2025-07-08", "2026-01-07",
                "2026-01-08", "2027-01-05",
            ]),
            "up": [True] * 6,
        })
        train, calibration, test = split_fold(rows, year=2026, calibration_months=6)
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(calibration.index.tolist(), [2])
        self.assertEqual(test.index.tolist(), [4])


if __name__ == "__main__":
    unittest.main()
