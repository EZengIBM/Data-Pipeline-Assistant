"""Tests for Dataset Profiler."""

import unittest
import pandas as pd
from core.profiler import profile_dataset, is_non_standard_column_name


class TestDatasetProfiler(unittest.TestCase):
    def test_is_non_standard_column_name(self):
        self.assertTrue(is_non_standard_column_name("First Name"))
        self.assertTrue(is_non_standard_column_name("order_id#"))
        self.assertTrue(is_non_standard_column_name("UserID"))
        self.assertFalse(is_non_standard_column_name("user_id"))
        self.assertFalse(is_non_standard_column_name("amount"))

    def test_profile_dataset_detects_issues(self):
        data = {
            "User ID": [1, 2, 2, 4, 5],
            "Customer Name": [" Alice ", "Bob", "Bob", "charlie", "N/A"],
            "Join Date": ["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-04", None],
            "Total Spend": ["$100.50", "$250.00", "$250.00", "$50.00", "0.0"]
        }
        df = pd.DataFrame(data)
        profile = profile_dataset(df)

        self.assertEqual(profile.row_count, 5)
        self.assertEqual(profile.column_count, 4)
        self.assertEqual(profile.duplicate_rows, 1)
        self.assertEqual(len(profile.columns), 4)

        # Check column issues
        user_col = next(c for c in profile.columns if c.name == "User ID")
        self.assertIn("unnormalized_name", user_col.issues)

        name_col = next(c for c in profile.columns if c.name == "Customer Name")
        self.assertIn("leading_trailing_whitespace", name_col.issues)
        self.assertIn("inconsistent_casing", name_col.issues)

        date_col = next(c for c in profile.columns if c.name == "Join Date")
        self.assertIn("date_as_text", date_col.issues)
        self.assertIn("contains_nulls", date_col.issues)


if __name__ == "__main__":
    unittest.main()
