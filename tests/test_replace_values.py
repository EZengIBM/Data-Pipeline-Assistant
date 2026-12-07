"""Tests for quoted value replacement from custom prompts, including values that contain periods."""

import unittest
import pandas as pd

from core.schema import ColumnProfile, DatasetProfile, OpType, TransformOp
from core.ops import apply_op, generate_sql_for_op
from llm.fallback_engine import FallbackEngine


def _profile(*names):
    cols = [
        ColumnProfile(name=n, dtype="object", total_count=4, null_count=0, null_pct=0.0, blank_count=0, unique_count=3)
        for n in names
    ]
    return DatasetProfile(row_count=4, column_count=len(cols), columns=cols)


class TestReplaceValues(unittest.TestCase):
    def test_replace_op_matches_exact_and_padded_values(self):
        df = pd.DataFrame({"Region": ["N. America", " N. America ", "Europe", None]})
        op = TransformOp(op_type=OpType.REPLACE_VALUES, params={"column": "Region", "old_value": "N. America", "new_value": "America"})
        out, metrics = apply_op(df, op)
        self.assertEqual(out["Region"].tolist()[:2], ["America", "America"])
        self.assertEqual(out["Region"].tolist()[2], "Europe")
        self.assertEqual(metrics["cells_replaced"], 2)

    def test_replace_op_missing_column_changes_nothing(self):
        df = pd.DataFrame({"Region": ["N. America"]})
        op = TransformOp(op_type=OpType.REPLACE_VALUES, params={"column": "Country", "old_value": "x", "new_value": "y"})
        out, metrics = apply_op(df, op)
        self.assertEqual(out["Region"].tolist(), ["N. America"])
        self.assertEqual(metrics["status"], "column_not_found")

    def test_replace_sql_is_generated(self):
        op = TransformOp(op_type=OpType.REPLACE_VALUES, params={"column": "Region", "old_value": "N. America", "new_value": "America"})
        sql = generate_sql_for_op("t", op, ["Region", "Amount"])
        self.assertIn("THEN 'America'", sql)
        self.assertIn('"Amount"', sql)

    def test_quoted_period_prompt_is_not_split(self):
        profile = _profile("Region")
        cards = FallbackEngine.synthesize_custom_proposals(
            profile=profile,
            user_prompt='Change all entries with region "N. America" to "America"'
        )
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].op.op_type, OpType.REPLACE_VALUES)
        self.assertEqual(cards[0].op.params["old_value"], "N. America")
        self.assertEqual(cards[0].op.params["new_value"], "America")

    def test_multi_clause_prompt_still_splits(self):
        profile = _profile("Amount", "Name")
        cards = FallbackEngine.synthesize_custom_proposals(
            profile=profile,
            user_prompt="Remove the $ from Amount. Remove all rows without Name"
        )
        self.assertEqual(len(cards), 2)


if __name__ == "__main__":
    unittest.main()
