"""Recommendations must follow the loaded data, never a previously loaded dataset."""
import os
import unittest

import pandas as pd

from core.profiler import profile_dataset
from core.schema import WorkflowType
from llm.client import LLMClient, profile_fingerprint

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app_ui.py")


def same_shape_frames():
    """Two different datasets with identical row count, column count, duplicate count and null count."""
    health = pd.DataFrame({"Patient ID #": range(1, 21), "Weight (kg)": [60 + i for i in range(20)]})
    money = pd.DataFrame({"Account Number #": range(1, 21), "Balance ($)": [100.0 * i for i in range(20)]})
    return health, money


class TestFingerprint(unittest.TestCase):
    def test_same_shape_different_columns_get_different_keys(self):
        health, money = same_shape_frames()
        ph, pm = profile_dataset(health), profile_dataset(money)
        self.assertEqual((ph.row_count, ph.column_count, ph.duplicate_rows, ph.total_null_cells),
                         (pm.row_count, pm.column_count, pm.duplicate_rows, pm.total_null_cells))
        self.assertNotEqual(profile_fingerprint(ph), profile_fingerprint(pm))
        client = LLMClient(models_dir="no_such_models_dir_for_tests")
        key = lambda p: client._compute_cache_key(p, WorkflowType.ETL, [], None, None, 0)
        self.assertNotEqual(key(ph), key(pm))
        self.assertEqual(key(ph), key(profile_dataset(health)))  # still stable for identical data

    def test_secondary_table_columns_change_the_key(self):
        health, money = same_shape_frames()
        base = profile_dataset(health)
        self.assertNotEqual(profile_fingerprint(base, {"t": profile_dataset(health)}),
                            profile_fingerprint(base, {"t": profile_dataset(money)}))

    def test_pools_for_two_same_shaped_datasets_do_not_mix(self):
        health, money = same_shape_frames()
        client = LLMClient(models_dir="no_such_models_dir_for_tests")
        titles = {}
        for name, df in (("health", health), ("money", money)):
            key = client.start_model_pool(profile_dataset(df), WorkflowType.ETL, [])
            pool = client.get_model_pool(key)
            titles[name] = " ".join(card.title for cards in pool.values() for card in cards)
        self.assertIn("Patient ID #", titles["health"])
        self.assertNotIn("Patient ID #", titles["money"])
        self.assertIn("Account Number #", titles["money"])


class TestRecommendationQuality(unittest.TestCase):
    def pool_for(self, df):
        client = LLMClient(models_dir="no_such_models_dir_for_tests")
        return client.get_model_pool(client.start_model_pool(profile_dataset(df), WorkflowType.ETL, []))

    def test_numeric_text_with_placeholders_is_not_offered_casing_cleanup(self):
        df = pd.DataFrame({"Amount": ["$1,200", "N/A", "$300", "n/a", "$45"] * 4,
                           "City": ["boston", "BOSTON", "Boston", "Denver", "denver"] * 4})
        profile = profile_dataset(df)
        issues = {c.name: c.issues for c in profile.columns}
        self.assertNotIn("inconsistent_casing", issues["Amount"])
        self.assertIn("inconsistent_casing", issues["City"])  # real text columns still are

    def test_domain_aware_features_come_before_generic_pairwise_math(self):
        df = pd.DataFrame({"Unit Price ($)": [10.0, 20.0, 30.0, 40.0, 50.0], "Quantity": [1, 2, 3, 4, 5],
                           "Shipping Weight": [2.0, 3.0, 1.0, 5.0, 4.0], "Order Date": ["2024-01-01"] * 5})
        titles = [c.title for c in self.pool_for(df)["features"]]
        generic = [i for i, t in enumerate(titles) if t.startswith("Product of")]
        specific = [i for i, t in enumerate(titles) if "Total Order Value" in t]
        self.assertTrue(specific, titles)
        if generic:
            self.assertLess(min(specific), min(generic), titles)

    def test_date_feature_wording_is_not_tied_to_healthcare(self):
        df = pd.DataFrame({"Order Date": ["2024-01-01", "2024-02-01", "2024-03-01"], "Total": [1.0, 2.0, 3.0]})
        titles = [c.title for c in self.pool_for(df)["features"]]
        self.assertTrue(any("Order Date" in t and "Days since" in t for t in titles), titles)
        self.assertFalse(any("Intake" in t for t in titles), titles)
        self.assertEqual(len([t for t in titles if "Days since" in t]), 1, titles)  # rule + candidate merged


class TestUiStateResets(unittest.TestCase):
    def load(self, at, domain):
        at.session_state["stage"] = 2
        at.run()
        at.selectbox(key="sample_domain").set_value(domain)
        at.run()
        at.button(key="btn_load_sample").click()
        at.run()
        at.session_state["stage"] = 3
        at.run()
        return {c.title for cards in at.session_state["rec_shown"].values() for c in cards}

    def test_loading_another_dataset_replaces_recommendations_and_plan(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(APP, default_timeout=120).run()
        health = self.load(at, "Healthcare")
        self.assertTrue(any("Patient" in t for t in health))
        next(b for b in at.button if str(b.key).startswith("accept_clean_")).click()
        at.run()
        self.assertEqual(len(at.session_state["pipeline_steps"]), 1)  # accepting must not wipe the list
        self.assertTrue(at.session_state["rec_shown"]["clean"])
        finance = self.load(at, "Finance & Banking")
        self.assertFalse(any("Patient" in t for t in finance), finance)
        self.assertTrue(any("Account" in t or "Customer" in t for t in finance), finance)
        self.assertEqual(at.session_state["pipeline_steps"], [])
        self.assertEqual(at.session_state["custom_requests"], [])


if __name__ == "__main__":
    unittest.main()
