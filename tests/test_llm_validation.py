"""Unit tests for LLM validation and Fallback Engine."""

import unittest
import pandas as pd

from core.schema import DatasetProfile, OpType, WorkflowType
from core.profiler import profile_dataset
from llm.validation import (
    extract_json_from_llm_response,
    validate_and_sanitize_proposals
)
from llm.fallback_engine import FallbackEngine
from llm.client import LLMClient


class TestLLMValidation(unittest.TestCase):
    def test_extract_json_from_markdown(self):
        text = """Here is the plan:
        ```json
        {
          "proposals": [
            {
              "id": "p1",
              "title": "Normalize Columns",
              "reason": "Fix dirty names",
              "measured_impact": "Renames 3 columns",
              "op": {"op_type": "normalize_columns", "params": {}}
            }
          ]
        }
        ```
        """
        extracted = extract_json_from_llm_response(text)
        self.assertIsNotNone(extracted)
        self.assertIn("proposals", extracted)
        self.assertEqual(len(extracted["proposals"]), 1)

    def test_validate_and_sanitize_proposals(self):
        raw = {
            "proposals": [
                {
                    "id": "p1",
                    "title": "Trim Whitespace",
                    "reason": "Removes spaces",
                    "measured_impact": "Cleans text",
                    "op": {"op_type": "trim_text", "params": {"columns": ["name", "non_existent_col"]}}
                }
            ]
        }
        df = pd.DataFrame({"name": [" Alice "], "age": [25]})
        profile = profile_dataset(df)

        cards = validate_and_sanitize_proposals(raw, profile)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].op.op_type, OpType.TRIM_TEXT)
        self.assertEqual(cards[0].op.params["columns"], ["name"])

    def test_fallback_engine_generates_valid_proposals(self):
        df = pd.DataFrame({
            "User ID": [1, 2, 2, 3],
            "Full Name ": ["  Alice", "Bob", "Bob", "N/A"],
            "Price": ["$10.50", "$20.00", "$20.00", "$15.00"]
        })
        profile = profile_dataset(df)
        proposals = FallbackEngine.generate_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[]
        )

        self.assertGreaterEqual(len(proposals), 2)
        self.assertLessEqual(len(proposals), 4)
        titles = [p.title for p in proposals]
        self.assertTrue(any("Normalize" in t or "Duplicate" in t or "Trim" in t for t in titles))

        # Test categorized proposals
        cat_proposals = FallbackEngine.generate_categorized_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[]
        )
        self.assertIn("clean", cat_proposals)
        self.assertIn("features", cat_proposals)
        self.assertIn("join", cat_proposals)
        self.assertGreaterEqual(len(cat_proposals["clean"]), 3)
        self.assertGreaterEqual(len(cat_proposals["features"]), 1)
        # No secondary tables means nothing to join
        self.assertEqual(len(cat_proposals["join"]), 0)

        secondary = {"lookup_table": profile_dataset(pd.DataFrame({"User ID": [1, 2], "Tier": ["gold", "silver"]}))}
        with_join = FallbackEngine.generate_categorized_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[],
            secondary_tables=secondary
        )
        self.assertGreaterEqual(len(with_join["join"]), 1)

    def test_llm_client_caching_and_fallback(self):
        client = LLMClient(models_dir="models")
        df = pd.DataFrame({"col_a": [1, 2, 2], "col_b": ["a", "b", "b"]})
        profile = profile_dataset(df)

        proposals_1 = client.generate_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[]
        )
        self.assertGreaterEqual(len(proposals_1), 2)

        # Call again to test cache hit
        proposals_2 = client.generate_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[]
        )
        self.assertEqual(len(proposals_1), len(proposals_2))

    def test_custom_tool_prompt_synthesis(self):
        client = LLMClient(models_dir="models")
        df = pd.DataFrame({
            "Monthly Debt": [500.0, 1200.0, 800.0],
            "Gross Income": [5000.0, 6000.0, 4000.0],
            "Patient Full Name": [" john doe ", "jane smith", "bob-ross"],
            "Admission Date": ["2023/01/15", "2023-04-12", "12-10-2022"]
        })
        profile = profile_dataset(df)

        # 1. Test case conversion prompt
        card_upper = client.generate_custom_tool_proposal(
            profile=profile,
            user_prompt="Convert Patient Full Name to UPPERCASE"
        )
        self.assertEqual(card_upper.op.op_type, OpType.STANDARDIZE_CASE)
        self.assertEqual(card_upper.op.params["case"], "upper")

        # 2. Test feature ratio prompt
        card_ratio = client.generate_custom_tool_proposal(
            profile=profile,
            user_prompt="Calculate Debt to Income ratio between Monthly Debt and Gross Income"
        )
        self.assertEqual(card_ratio.op.op_type, OpType.ENGINEER_FEATURE)
        self.assertEqual(card_ratio.op.params["expression_type"], "ratio")

        # 3. Test date parsing prompt
        card_dates = client.generate_custom_tool_proposal(
            profile=profile,
            user_prompt="Format and parse Admission Date to standard date"
        )
        self.assertEqual(card_dates.op.op_type, OpType.PARSE_DATES)

        # 4. Test difference calculation prompt
        card_diff = client.generate_custom_tool_proposal(
            profile=profile,
            user_prompt="Subtract Monthly Debt from Gross Income to find net difference"
        )
        self.assertEqual(card_diff.op.op_type, OpType.ENGINEER_FEATURE)
        self.assertEqual(card_diff.op.params["expression_type"], "difference")


if __name__ == "__main__":
    unittest.main()
