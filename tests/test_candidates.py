"""Tests for context-aware recommendation candidates derived from the dataset profile."""

import unittest

from core.profiler import profile_dataset
from core.sample_data import generate_ecommerce_dataset, generate_healthcare_dataset
from core.schema import ColumnProfile, DatasetProfile, OpType
from llm.candidates import build_candidate_pool, _is_measure, _snake


def _col(name, dtype="object", issues=None, null_count=0, blank_count=0):
    return ColumnProfile(
        name=name, dtype=dtype, total_count=100, null_count=null_count,
        null_pct=float(null_count), blank_count=blank_count, unique_count=10,
        issues=issues or [],
    )


class TestCandidates(unittest.TestCase):
    def test_snake_strips_symbols(self):
        self.assertEqual(_snake("Order ID #"), "order_id")
        self.assertEqual(_snake("Unit Price ($)"), "unit_price")

    def test_identifiers_are_not_measures(self):
        self.assertFalse(_is_measure(_col("Customer ID #", dtype="int64")))
        self.assertTrue(_is_measure(_col("Unit Price ($)", dtype="float64")))

    def test_cleaning_is_tied_to_real_issues(self):
        profile = DatasetProfile(row_count=100, column_count=2, columns=[
            _col("Amount ($)", issues=["numeric_as_text", "sentinel_null_values"], blank_count=3),
            _col("Name", issues=["leading_trailing_whitespace"]),
        ])
        pool = build_candidate_pool(profile)
        ops = [c.op.op_type for c in pool["clean"]]
        self.assertIn(OpType.CAST_TYPES, ops)
        self.assertIn(OpType.STANDARDIZE_NULLS, ops)
        self.assertIn(OpType.TRIM_TEXT, ops)
        self.assertNotIn(OpType.PARSE_DATES, ops)

    def test_features_skip_identifier_columns(self):
        profile = DatasetProfile(row_count=100, column_count=2, columns=[
            _col("Customer ID #", dtype="int64"),
            _col("Unit Price ($)", dtype="float64"),
        ])
        for card in build_candidate_pool(profile)["features"]:
            self.assertNotIn("customer_id", card.op.params.get("new_column", "").lower())
            self.assertNotIn("Customer ID #", card.op.params.get("source_columns", []))

    def test_joins_use_shared_keys_from_secondary_tables(self):
        primary = DatasetProfile(row_count=10, column_count=2, columns=[_col("Order ID #"), _col("Total")])
        secondary = {"shipping": DatasetProfile(row_count=10, column_count=2, columns=[_col("Order ID #"), _col("Carrier")])}
        joins = build_candidate_pool(primary, secondary)["join"]
        self.assertEqual(len(joins), 1)
        self.assertEqual(joins[0].op.params["right_table_name"], "shipping")
        self.assertEqual(joins[0].op.params["left_on"], ["Order ID #"])

    def test_no_secondary_tables_means_no_joins(self):
        profile = DatasetProfile(row_count=10, column_count=1, columns=[_col("A")])
        self.assertEqual(build_candidate_pool(profile, None)["join"], [])

    def test_real_sample_datasets_produce_relevant_cards(self):
        df, secondary = generate_ecommerce_dataset()
        pool = build_candidate_pool(
            profile_dataset(df),
            {k: profile_dataset(v) for k, v in secondary.items()},
        )
        self.assertGreater(len(pool["clean"]), 0)
        self.assertGreater(len(pool["join"]), 0)
        for card in pool["join"]:
            self.assertIn(card.op.params["right_table_name"], secondary)

    def test_healthcare_has_feature_on_real_measures(self):
        df, _ = generate_healthcare_dataset()
        pool = build_candidate_pool(profile_dataset(df))
        self.assertGreater(len(pool["features"]), 0)
        for card in pool["features"]:
            for src in card.op.params["source_columns"]:
                self.assertNotIn("Patient ID", src)


if __name__ == "__main__":
    unittest.main()
