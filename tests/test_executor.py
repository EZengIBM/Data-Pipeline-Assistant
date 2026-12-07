"""Unit tests for Pipeline Executor."""

import gc
import os
import tempfile
import unittest
import pandas as pd

from core.schema import OpType, PipelinePlan, PipelineStep, TransformOp, WorkflowType
from core.executor import (
    PipelineExecutor,
    save_pipeline_plan_json,
    load_pipeline_plan_json
)


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "User ID": [1, 2, 2, 3],
            "Name": [" Alice ", "Bob", "Bob", "Charlie"],
            "Amount": ["10", "20", "20", "30"]
        })
        self._temp_dir = tempfile.TemporaryDirectory(prefix="dpa-executor-test-")
        self.test_db = os.path.join(self._temp_dir.name, "test_pipeline.db")
        self.test_json = os.path.join(self._temp_dir.name, "test_plan.json")

    def tearDown(self):
        gc.collect()
        if os.path.exists(self.test_db):
            try:
                os.remove(self.test_db)
            except Exception:
                pass
        if os.path.exists(self.test_json):
            try:
                os.remove(self.test_json)
            except Exception:
                pass
        self._temp_dir.cleanup()

    def test_execute_stream_success(self):
        steps = [
            PipelineStep(
                id="s1",
                title="Normalize Columns",
                op=TransformOp(op_type=OpType.NORMALIZE_COLUMNS, params={})
            ),
            PipelineStep(
                id="s2",
                title="Deduplicate",
                op=TransformOp(op_type=OpType.DEDUPLICATE, params={})
            )
        ]
        plan = PipelinePlan(name="Test Plan", workflow=WorkflowType.ETL, steps=steps)
        executor = PipelineExecutor(db_path=self.test_db)

        events = []
        final_df = None
        for df_step, event in executor.execute_stream(self.df, plan):
            events.append(event)
            final_df = df_step

        self.assertGreater(len(events), 0)
        self.assertEqual(len(final_df), 3)
        self.assertIn("user_id", final_df.columns)
        self.assertEqual(steps[0].status, "completed")
        self.assertEqual(steps[1].status, "completed")

    def test_save_and_read_sqlite(self):
        executor = PipelineExecutor(db_path=self.test_db)
        rows_saved = executor.save_to_sqlite(self.df, table_name="test_table")
        self.assertEqual(rows_saved, 4)

        read_df = executor.read_from_sqlite(table_name="test_table")
        self.assertEqual(len(read_df), 4)

    def test_save_and_load_plan_json(self):
        plan = PipelinePlan(
            name="Sample Export Plan",
            workflow=WorkflowType.ETL,
            steps=[
                PipelineStep(
                    id="step_1",
                    title="Trim Text",
                    op=TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": ["Name"]})
                )
            ]
        )
        save_pipeline_plan_json(plan, self.test_json)
        loaded = load_pipeline_plan_json(self.test_json)

        self.assertEqual(loaded.name, "Sample Export Plan")
        self.assertEqual(len(loaded.steps), 1)
        self.assertEqual(loaded.steps[0].op.op_type, OpType.TRIM_TEXT)



if __name__ == "__main__":
    unittest.main()
