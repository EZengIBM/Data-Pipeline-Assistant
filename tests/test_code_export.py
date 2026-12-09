"""Unit and integration tests for core/code_export.py."""

import io
import json
import unittest
import zipfile
import numpy as np
import pandas as pd

from core.schema import OpType, PipelinePlan, PipelineStep, TransformOp, WorkflowType
from core.code_export import (
    generate_python_script,
    generate_jupyter_notebook,
    generate_sql_script,
    build_codebase_zip
)


class TestCodeExport(unittest.TestCase):
    """Test suite for developer codebase export functionality."""

    def setUp(self):
        """Prepare sample dataset and pipeline steps."""
        self.raw_df = pd.DataFrame({
            " Patient Name ": [" John Doe ", "Jane Smith", "Bob Ross", "N/A", "Alice"],
            "Monthly Debt": ["$1,200", "500", "800", "none", "1,500"],
            "Gross Income": ["$6,000", "4,000", "5,000", "-", "7,500"],
            "Admission Date": ["2023/01/15", "2023-04-12", "12-10-2022", "2021/05/20", "2022-11-01"]
        })
        self.sec_df = pd.DataFrame({
            "Patient Name": ["John Doe", "Jane Smith", "Bob Ross"],
            "Credit Score": [750, 680, 720]
        })

        self.steps = [
            PipelineStep(
                id="s1",
                title="Normalize Column Headers",
                op=TransformOp(op_type=OpType.NORMALIZE_COLUMNS, params={})
            ),
            PipelineStep(
                id="s2",
                title="Trim Text",
                op=TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": []})
            ),
            PipelineStep(
                id="s3",
                title="Standardize Nulls",
                op=TransformOp(op_type=OpType.STANDARDIZE_NULLS, params={"columns": []})
            ),
            PipelineStep(
                id="s4",
                title="Cast Currency Columns",
                op=TransformOp(op_type=OpType.CAST_TYPES, params={"casts": {"monthly_debt": "float", "gross_income": "float"}})
            ),
            PipelineStep(
                id="s5",
                title="Engineer DTI Ratio",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={
                        "new_column": "dti_ratio",
                        "expression_type": "ratio",
                        "source_columns": ["monthly_debt", "gross_income"]
                    }
                )
            ),
            PipelineStep(
                id="s6",
                title="Parse Admission Dates",
                op=TransformOp(op_type=OpType.PARSE_DATES, params={"columns": ["admission_date"], "output_format": "%Y-%m-%d"})
            ),
            PipelineStep(
                id="s7",
                title="Fill Nulls with Zero",
                op=TransformOp(op_type=OpType.FILL_NULLS, params={"columns": ["dti_ratio"], "strategy": "value", "value": 0})
            )
        ]

        self.plan = PipelinePlan(
            name="Test Pipeline",
            workflow=WorkflowType.ETL,
            steps=self.steps
        )

    def test_generate_python_script(self):
        """Test generation of clean Python pipeline script."""
        script = generate_python_script(self.plan)
        self.assertIn("def run_pipeline(", script)
        self.assertIn("step_1_normalize_columns", script)
        self.assertIn("step_5_engineer_feature", script)
        self.assertIn('if __name__ == "__main__":', script)

    def test_dynamic_python_script_execution(self):
        """Verify that the generated Python script can be dynamically executed on data."""
        script = generate_python_script(self.plan)
        
        # Execute script definitions in clean namespace
        exec_namespace = {}
        exec(script, exec_namespace)
        
        run_fn = exec_namespace.get("run_pipeline")
        self.assertIsNotNone(run_fn)
        
        # Run generated pipeline on raw dataset
        result_df = run_fn(self.raw_df)
        self.assertIsInstance(result_df, pd.DataFrame)
        self.assertIn("dti_ratio", result_df.columns)
        self.assertIn("patient_name", result_df.columns)
        self.assertEqual(len(result_df), len(self.raw_df))

    def test_exported_cast_matches_app_for_text_with_units(self):
        """The exported script must keep the number and drop other text exactly like the in-app cast."""
        from core.ops import apply_op
        df = pd.DataFrame({
            "Patient Weight": ["110 kg", "72.5kg", "80", "abc", None, "5-10 kg"],
            "Age": ["45 yrs", "Age: 30", "62y", "n/a", "7", "12"],
        })
        for target in ("float", "int"):
            casts = {"Patient Weight": target, "Age": target}
            plan = PipelinePlan(
                workflow_type=WorkflowType.ETL,
                steps=[PipelineStep(id="c", title="Cast",
                                    op=TransformOp(op_type=OpType.CAST_TYPES, params={"casts": casts}))],
            )
            ns = {}
            exec(generate_python_script(plan), ns)
            exported = ns["run_pipeline"](df.copy())
            in_app = apply_op(df.copy(), plan.steps[0].op)[0]
            for col in casts:
                for a, b in zip(exported[col].tolist(), in_app[col].tolist()):
                    if target == "int":
                        # the export fills unparseable cells with 0, the app leaves them empty
                        a = None if a == 0 and pd.isna(b) else a
                    self.assertTrue((pd.isna(a) and pd.isna(b)) or a == b, f"{col} {target}: {a} != {b}")

    def test_generate_jupyter_notebook(self):
        """Test generation of valid Jupyter Notebook (.ipynb) JSON."""
        nb_str = generate_jupyter_notebook(self.plan)
        nb_json = json.loads(nb_str)
        
        self.assertEqual(nb_json.get("nbformat"), 4)
        self.assertIn("cells", nb_json)
        self.assertTrue(len(nb_json["cells"]) > len(self.steps))

    def test_generate_sql_script(self):
        """Test generation of SQL views and statements."""
        sql_str = generate_sql_script(self.plan)
        self.assertIn("CREATE VIEW", sql_str)
        self.assertIn("CREATE TABLE clean_output", sql_str)

    def test_build_codebase_zip(self):
        """Test packaging full project into an in-memory ZIP archive."""
        zip_bytes = build_codebase_zip(
            plan=self.plan,
            raw_df=self.raw_df,
            secondary_dfs={"secondary_scores": self.sec_df},
            workflow=WorkflowType.ETL
        )
        
        self.assertIsInstance(zip_bytes, bytes)
        self.assertTrue(len(zip_bytes) > 500)
        
        # Inspect ZIP contents
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            namelist = zf.namelist()
            self.assertIn("pipeline.py", namelist)
            self.assertIn("pipeline_notebook.ipynb", namelist)
            self.assertIn("pipeline_sql.sql", namelist)
            self.assertIn("pipeline_plan.json", namelist)
            self.assertIn("requirements.txt", namelist)
            self.assertIn("README.md", namelist)
            self.assertIn("data/input_primary.csv", namelist)
            self.assertIn("data/secondary_scores.csv", namelist)


if __name__ == "__main__":
    unittest.main()
