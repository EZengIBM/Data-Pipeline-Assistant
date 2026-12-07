"""End-to-End integration tests for the Data Pipeline Assistant."""

import gc
import os
import tempfile
import unittest
import pandas as pd

from core.schema import WorkflowType
from core.profiler import profile_dataset, load_dataset_from_file
from core.executor import PipelineExecutor, save_pipeline_plan_json, load_pipeline_plan_json
from llm.client import LLMClient


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self):
        self.csv_path = "data/sample_dirty_data.csv"
        self._temp_dir = tempfile.TemporaryDirectory(prefix="dpa-e2e-test-")
        self.test_db = os.path.join(self._temp_dir.name, "e2e_test.db")
        self.test_plan_path = os.path.join(self._temp_dir.name, "e2e_plan.json")

    def tearDown(self):
        gc.collect()
        if os.path.exists(self.test_db):
            try:
                os.remove(self.test_db)
            except Exception:
                pass
        if os.path.exists(self.test_plan_path):
            try:
                os.remove(self.test_plan_path)
            except Exception:
                pass
        self._temp_dir.cleanup()

    def test_full_etl_flow(self):
        # 1. Load data
        self.assertTrue(os.path.exists(self.csv_path))
        df = pd.read_csv(self.csv_path)
        self.assertGreaterEqual(len(df), 500)

        # 2. Profile data
        profile = profile_dataset(df)
        self.assertGreaterEqual(profile.duplicate_rows, 1)
        self.assertGreater(profile.total_null_cells, 0)
        self.assertTrue(any("spaces" in s or "unstandardized" in s for s in profile.summary_issues))

        # 3. LLM Generates proposals
        client = LLMClient(models_dir="models")
        proposals = client.generate_proposals(
            profile=profile,
            workflow=WorkflowType.ETL,
            applied_steps=[]
        )
        self.assertGreaterEqual(len(proposals), 2)

        # 4. Convert all proposals into a PipelinePlan
        from core.schema import PipelinePlan, PipelineStep
        steps = [
            PipelineStep(
                id=f"step_{i+1}",
                title=p.title,
                op=p.op
            )
            for i, p in enumerate(proposals)
        ]
        plan = PipelinePlan(
            name="E2E Cleaning Plan",
            workflow=WorkflowType.ETL,
            steps=steps
        )

        # 5. Execute pipeline
        executor = PipelineExecutor(db_path=self.test_db)
        events = []
        final_df = None
        for df_step, event in executor.execute_stream(df, plan):
            events.append(event)
            final_df = df_step

        self.assertIsNotNone(final_df)
        self.assertGreater(len(events), 0)

        # 6. Save to SQLite
        rows_saved = executor.save_to_sqlite(final_df, table_name="clean_e2e")
        self.assertEqual(rows_saved, len(final_df))

        # 7. Verify SQLite reading
        df_read = executor.read_from_sqlite("clean_e2e")
        self.assertEqual(len(df_read), len(final_df))

        # 8. Save & Load Plan JSON
        save_pipeline_plan_json(plan, self.test_plan_path)
        loaded_plan = load_pipeline_plan_json(self.test_plan_path)
        self.assertEqual(len(loaded_plan.steps), len(steps))


if __name__ == "__main__":
    unittest.main()
