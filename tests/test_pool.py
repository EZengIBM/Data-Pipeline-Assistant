"""Tests for the model-backed recommendation pool helpers. These do not load the model."""

import unittest

from core.schema import OpType, ProposalCard, TransformOp
from llm.client import classify_section, card_signature, merge_into_pool


def _card(op_type, params=None, title="t"):
    return ProposalCard(
        id="prop_test",
        title=title,
        reason="r",
        measured_impact="m",
        category="cleaning",
        op=TransformOp(op_type=op_type, params=params or {}),
        estimated_rows_affected=0,
    )


class TestPoolHelpers(unittest.TestCase):
    def test_classify_by_op_type_ignores_model_category(self):
        self.assertEqual(classify_section(_card(OpType.JOIN_DATASETS)), "join")
        self.assertEqual(classify_section(_card(OpType.ENGINEER_FEATURE)), "features")
        self.assertEqual(classify_section(_card(OpType.DEDUPLICATE)), "clean")
        self.assertEqual(classify_section(_card(OpType.REPLACE_VALUES)), "clean")

    def test_signature_ignores_title_and_param_order(self):
        a = _card(OpType.CAST_TYPES, {"casts": {"x": "float"}, "b": 1}, title="one")
        b = _card(OpType.CAST_TYPES, {"b": 1, "casts": {"x": "float"}}, title="two")
        self.assertEqual(card_signature(a), card_signature(b))

    def test_merge_dedupes_and_routes_sections(self):
        pool = {"clean": [], "features": [], "join": []}
        batch = [
            _card(OpType.DEDUPLICATE),
            _card(OpType.DEDUPLICATE),
            _card(OpType.ENGINEER_FEATURE, {"name": "ratio"}),
            _card(OpType.JOIN_DATASETS, {"on": "id"}),
        ]
        added = merge_into_pool(pool, batch)
        self.assertEqual(added, 3)
        self.assertEqual(len(pool["clean"]), 1)
        self.assertEqual(len(pool["features"]), 1)
        self.assertEqual(len(pool["join"]), 1)

    def test_merge_skips_cards_already_in_pool(self):
        pool = {"clean": [_card(OpType.DEDUPLICATE)], "features": [], "join": []}
        added = merge_into_pool(pool, [_card(OpType.DEDUPLICATE, title="again")])
        self.assertEqual(added, 0)
        self.assertEqual(len(pool["clean"]), 1)


if __name__ == "__main__":
    unittest.main()
