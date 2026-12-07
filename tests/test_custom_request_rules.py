"""Rule-engine handling of 'remove rows with no value' requests, and of requests it cannot understand."""

import unittest

import pandas as pd

from core.ops import apply_op
from core.profiler import profile_dataset
from core.schema import OpType
from llm.fallback_engine import FallbackEngine, wants_row_removal


def _frame():
    return pd.DataFrame({
        "Order ID #": [1, 2, 3, 4, 5],
        "Unit Price ($)": ["$10.00", "N/A", None, "$7.50", "-"],
        "Product Category": ["A", "B", None, "A", "B"],
    })


class TestRowRemovalPhrasing(unittest.TestCase):
    def test_phrasings_that_mean_remove_rows_with_no_value(self):
        for text in (
            "Remove all entries with an empty/null Unit Price",
            "Remove all entries with an empty or null Unit Price",
            "Remove all rows without a Unit Price",
            "Drop rows where Unit Price is blank",
            "Delete the rows that have no Unit Price",
            "get rid of rows with missing Unit Price",
            "Exclude rows where Unit Price is NaN",
            "drop null rows",
        ):
            self.assertTrue(wants_row_removal(text), text)

    def test_requests_that_are_not_row_removal(self):
        for text in (
            "Remove empty spaces from Product Category",   # a trim, not a row removal
            "Remove the dollar sign from Unit Price",
            "Remove duplicate rows",
            "Fill missing Unit Price with the median",     # keeps the rows
            "Show me the null counts",
        ):
            self.assertFalse(wants_row_removal(text), text)


class TestDropNullsCards(unittest.TestCase):
    def setUp(self):
        self.profile = profile_dataset(_frame())

    def test_card_targets_only_the_named_column(self):
        cards = FallbackEngine.synthesize_custom_proposals(
            self.profile, "Remove all entries with an empty/null Unit Price")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].op.op_type, OpType.DROP_NULLS)
        self.assertEqual(cards[0].op.params["columns"], ["Unit Price ($)"])
        self.assertEqual(cards[0].op.params["how"], "any")

    def test_all_rows_is_not_how_all(self):
        cards = FallbackEngine.synthesize_custom_proposals(self.profile, "Remove all rows without a Unit Price")
        self.assertEqual(cards[0].op.params["how"], "any")

    def test_two_clause_request_gives_cast_then_drop_and_removes_every_gap(self):
        cards = FallbackEngine.synthesize_custom_proposals(
            self.profile,
            "Remove the dollar sign from Unit Price. Remove all entries with an empty/null Unit Price")
        self.assertEqual([c.op.op_type for c in cards], [OpType.CAST_TYPES, OpType.DROP_NULLS])
        out = _frame()
        for card in cards:
            out, _ = apply_op(out, card.op)
        # cast turns 'N/A' and '-' into nulls, then the drop removes them along with the real None
        self.assertEqual(out["Order ID #"].tolist(), [1, 4])
        self.assertEqual(int(out["Unit Price ($)"].isna().sum()), 0)

    def test_card_warns_that_placeholders_survive_a_drop_run_first(self):
        card = FallbackEngine.synthesize_custom_proposals(self.profile, "Remove rows without a Unit Price")[0]
        self.assertIn("placeholders", card.reason)


class TestUnmatchedRequests(unittest.TestCase):
    def setUp(self):
        self.profile = profile_dataset(_frame())

    def test_nonsense_request_gets_no_card_instead_of_an_unrelated_ratio(self):
        self.assertEqual(FallbackEngine.synthesize_custom_proposals(self.profile, "Make the weather nicer"), [])
        self.assertIsNone(FallbackEngine.synthesize_custom_proposal(self.profile, "Make the weather nicer"))

    def test_calculation_requests_still_reach_the_ratio_default(self):
        cards = FallbackEngine.synthesize_custom_proposals(self.profile, "Calculate a ratio for me")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].op.op_type, OpType.ENGINEER_FEATURE)

    def test_dollar_symbol_request_is_a_cast_not_a_ratio(self):
        cards = FallbackEngine.synthesize_custom_proposals(self.profile, "Remove the $ from Unit Price ($)")
        self.assertEqual([c.op.op_type for c in cards], [OpType.CAST_TYPES])

    def test_other_recognised_requests_are_unchanged(self):
        self.assertEqual(
            FallbackEngine.synthesize_custom_proposals(self.profile, "Remove duplicate rows")[0].op.op_type,
            OpType.DEDUPLICATE)
        self.assertEqual(
            FallbackEngine.synthesize_custom_proposals(self.profile, "Remove empty spaces from Product Category")[0].op.op_type,
            OpType.TRIM_TEXT)


if __name__ == "__main__":
    unittest.main()
