"""Tests for messy money/quantity parsing used by engineered features."""
import unittest

import numpy as np
import pandas as pd

from core.ops import _to_number, engineer_feature_op


class TestToNumber(unittest.TestCase):
    def test_parses_currency_formats(self):
        cases = {
            "$1,567,903.04": 1567903.04,
            "2003.07 USD": 2003.07,
            "$359.19": 359.19,
            "1,821,644.53": 1821644.53,
            "782.75": 782.75,
        }
        parsed = _to_number(pd.Series(list(cases.keys()))).tolist()
        for expected, actual in zip(cases.values(), parsed):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_decimal_comma_is_decimal(self):
        parsed = _to_number(pd.Series(["1749,00", "492865,99", "-42,50"])).tolist()
        self.assertEqual(parsed, [1749.0, 492865.99, -42.5])

    def test_non_numeric_text_becomes_nan(self):
        parsed = _to_number(pd.Series(["N/A", "abc", None])).tolist()
        self.assertTrue(all(np.isnan(v) for v in parsed))

    def test_numeric_dtype_passes_through(self):
        parsed = _to_number(pd.Series([1.5, 2.0])).tolist()
        self.assertEqual(parsed, [1.5, 2.0])


class TestRatioFeature(unittest.TestCase):
    def test_ratio_uses_parsed_values(self):
        df = pd.DataFrame({"gross": ["$1,000.00", "2,000.00 USD"], "qty": ["10", "4"]})
        out, _ = engineer_feature_op(
            df.copy(),
            {"new_column": "unit", "expression_type": "ratio", "source_columns": ["gross", "qty"]},
            None,
        )
        self.assertEqual(out["unit"].tolist(), [100.0, 500.0])


if __name__ == "__main__":
    unittest.main()
