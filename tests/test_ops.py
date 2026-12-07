"""Unit tests for pipeline cleaning, feature engineering, and join operations."""

import unittest
import pandas as pd
import numpy as np

from core.schema import OpType, TransformOp
from core.ops import (
    apply_op,
    simulate_step,
    normalize_column_name,
    generate_sql_for_op
)


class TestOps(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "User ID": [1, 2, 2, 4],
            "Customer Name ": ["  Alice ", "BOB", "BOB", "N/A"],
            "Amount": ["$100.00", "$250.50", "$250.50", "$50.00"],
            "Income": ["500", "1000", "1000", "200"],
            "Status": ["active", "pending", "pending", "active"]
        })

    def test_normalize_column_name(self):
        self.assertEqual(normalize_column_name("Order ID #"), "order_id")
        self.assertEqual(normalize_column_name(" Total   Cost ($) "), "total_cost")

    def test_normalize_columns_op(self):
        op = TransformOp(op_type=OpType.NORMALIZE_COLUMNS, params={})
        df_out, metrics = apply_op(self.df, op)
        self.assertIn("user_id", df_out.columns)
        self.assertIn("customer_name", df_out.columns)
        self.assertEqual(metrics["columns_renamed"], 5)

    def test_trim_text_op(self):
        op = TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": ["Customer Name "]})
        df_out, metrics = apply_op(self.df, op)
        self.assertEqual(df_out["Customer Name "].iloc[0], "Alice")
        self.assertGreaterEqual(metrics["cells_trimmed"], 1)

    def test_standardize_nulls_op(self):
        op = TransformOp(op_type=OpType.STANDARDIZE_NULLS, params={"columns": ["Customer Name "]})
        df_out, metrics = apply_op(self.df, op)
        self.assertTrue(pd.isna(df_out["Customer Name "].iloc[3]))
        self.assertEqual(metrics["nulls_standardized"], 1)

    def test_deduplicate_op(self):
        op = TransformOp(op_type=OpType.DEDUPLICATE, params={})
        df_out, metrics = apply_op(self.df, op)
        self.assertEqual(len(df_out), 3)
        self.assertEqual(metrics["duplicates_removed"], 1)

    def test_cast_types_op(self):
        op = TransformOp(op_type=OpType.CAST_TYPES, params={"casts": {"Amount": "float"}})
        df_out, metrics = apply_op(self.df, op)
        self.assertEqual(df_out["Amount"].iloc[0], 100.00)
        self.assertEqual(df_out["Amount"].iloc[1], 250.50)

    def test_engineer_feature_ratio(self):
        # Cast to float first
        df_num = self.df.copy()
        df_num["Amount"] = [100.0, 250.0, 250.0, 50.0]
        df_num["Income"] = [500.0, 1000.0, 1000.0, 200.0]

        op = TransformOp(
            op_type=OpType.ENGINEER_FEATURE,
            params={
                "new_column": "amount_to_income_ratio",
                "expression_type": "ratio",
                "source_columns": ["Amount", "Income"]
            }
        )
        df_out, metrics = apply_op(df_num, op)
        self.assertIn("amount_to_income_ratio", df_out.columns)
        self.assertEqual(df_out["amount_to_income_ratio"].iloc[0], 0.2)

    def test_join_datasets_op(self):
        sec_df = pd.DataFrame({
            "User ID": [1, 2, 4],
            "Tier": ["Gold", "Silver", "Bronze"]
        })
        op = TransformOp(
            op_type=OpType.JOIN_DATASETS,
            params={
                "right_table_name": "user_tiers",
                "left_on": ["User ID"],
                "right_on": ["User ID"],
                "how": "left"
            }
        )
        df_out, metrics = apply_op(self.df, op, context_tables={"user_tiers": sec_df})
        self.assertIn("Tier", df_out.columns)
        self.assertEqual(len(df_out), 4)

    def test_null_handling_strategies(self):
        df_nulls = pd.DataFrame({
            "num_val": [10.0, np.nan, 30.0, 40.0],
            "cat_val": ["A", "A", np.nan, "B"],
            "seq_val": ["start", np.nan, np.nan, "end"]
        })

        # Test Mean imputation
        op_mean = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["num_val"], "strategy": "mean"})
        df_mean, m_mean = apply_op(df_nulls, op_mean)
        self.assertAlmostEqual(df_mean["num_val"].iloc[1], 26.666666, places=4)
        self.assertEqual(m_mean["cells_filled"], 1)

        # Test Median imputation
        op_median = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["num_val"], "strategy": "median"})
        df_med, m_med = apply_op(df_nulls, op_median)
        self.assertEqual(df_med["num_val"].iloc[1], 30.0)

        # Test Mode imputation
        op_mode = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["cat_val"], "strategy": "mode"})
        df_mode, m_mode = apply_op(df_nulls, op_mode)
        self.assertEqual(df_mode["cat_val"].iloc[2], "A")

        # Test Constant Value fill
        op_val = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["cat_val"], "strategy": "value", "value": "Unknown"})
        df_val, m_val = apply_op(df_nulls, op_val)
        self.assertEqual(df_val["cat_val"].iloc[2], "Unknown")

        # Test Forward Fill (ffill)
        op_ffill = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["seq_val"], "strategy": "ffill"})
        df_ffill, m_ffill = apply_op(df_nulls, op_ffill)
        self.assertEqual(df_ffill["seq_val"].iloc[1], "start")
        self.assertEqual(df_ffill["seq_val"].iloc[2], "start")

        # Test Drop Nulls
        op_drop = TransformOp(op_type=OpType.DROP_NULLS, params={"columns": ["num_val"], "how": "any"})
        df_drop, m_drop = apply_op(df_nulls, op_drop)
        self.assertEqual(len(df_drop), 3)
        self.assertEqual(m_drop["rows_dropped"], 1)

    def test_sample_datasets_500_plus_rows(self):
        from core.sample_data import (
            generate_healthcare_dataset,
            generate_finance_dataset,
            generate_sports_dataset,
            generate_ecommerce_dataset
        )
        for gen_fn in [generate_healthcare_dataset, generate_finance_dataset, generate_sports_dataset, generate_ecommerce_dataset]:
            primary_df, sec_map = gen_fn(n_rows=520)
            self.assertGreaterEqual(len(primary_df), 500)
            self.assertGreaterEqual(primary_df.duplicated().sum(), 1)
            self.assertGreaterEqual(len(sec_map), 4)  # 4 secondary tables + 1 primary = 5 total tables
            for sec_name, sec_df in sec_map.items():
                self.assertGreaterEqual(len(sec_df), 450)


if __name__ == "__main__":
    unittest.main()
