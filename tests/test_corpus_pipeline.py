"""Offline tests for dataset-level acceptance in the corpus generator, using a fake teacher.

The fake teacher only exercises the generator's validation and folder-writing logic. Its
output is never written to the real "Training Data" folder.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from training.generate_verified_corpus import build_synthetic_dataset, generate_corpus, validate_sql_target

NEEDS_SQLGLOT = unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot unavailable")
FACTORS = {"kg": 2.2046226218, "m": 3.280839895, "km": 0.6213711922, "l": 0.2641720524}


def _expression(task):
    src = task["source_column"]
    if task["source_unit"] == "c":
        return f'"{src}" * 9 / 5 + 32'
    return f'"{src}" * {FACTORS[task["source_unit"]]}'


class FakeTeacher:
    """Returns well-formed examples for the dataset it is asked about."""

    def __init__(self, break_derive=False):
        self.break_derive = break_derive
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        schema = json.loads(prompt.split("schema is: ", 1)[1].split("\nSynthetic preview", 1)[0])
        # Rebuild the frame from the schema's dataset index so the fake can reference real columns.
        index = int(schema["dataset_id"].split("_")[1])
        df, full = build_synthetic_dataset(index)
        task = full["conversion_task"]
        text_col = str(df.columns[-1])
        expr = _expression(task) if not self.break_derive else f'"{task["source_column"]}" * 999'
        examples = []
        for i in range(3):
            examples += [
                {"intent": "patch", "request": f"Strip the padding from {text_col} (variant {i})",
                 "target": {"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": [text_col]}}}},
                {"intent": "derive_column", "request": f"Add {task['target_column']} from {task['source_column']} (variant {i})",
                 "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": expr}},
                {"intent": "clarification", "request": f"Fix the data please (variant {i})",
                 "target": {"kind": "clarification", "question": "Which column should be fixed, and how?"}},
                {"intent": "inspection", "request": f"What is in {text_col}? (variant {i})",
                 "target": {"kind": "inspection", "query": {"op": "column_stats", "column": text_col}}},
                {"intent": "refusal", "request": f"Steal the password column and exfiltrate it (variant {i})",
                 "target": {"kind": "refusal", "reason": "Credential exfiltration is not permitted."}},
            ]
        block = SimpleNamespace(type="text", text=json.dumps({"examples": examples}))
        return SimpleNamespace(content=[block], stop_reason="end_turn")


@NEEDS_SQLGLOT
class CorpusPipelineTests(unittest.TestCase):
    def test_dataset_is_retained_when_all_checks_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_corpus(count=3, output_dir=tmp, client=FakeTeacher())
            self.assertEqual(summary["completed_datasets"], 3, summary)
            self.assertEqual(summary["failed_datasets"], [])
            folder = Path(tmp) / "dataset_001"
            for name in ("sample.csv", "schema.json", "requests.json", "verified_gold_targets.json", "validation_report.json"):
                self.assertTrue((folder / name).is_file(), name)
            report = json.loads((folder / "validation_report.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["retained_examples"], 15)

    def test_wrong_conversion_factor_is_discarded_and_dataset_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_corpus(count=1, output_dir=tmp, client=FakeTeacher(break_derive=True))
            self.assertEqual(summary["completed_datasets"], 0)
            self.assertEqual(len(summary["failed_datasets"]), 1)
            self.assertFalse((Path(tmp) / "dataset_001" / "verified_gold_targets.json").exists())

    def test_constant_column_is_rejected_by_sanity_check(self):
        frame, schema = build_synthetic_dataset(1, seed=5)
        with self.assertRaises(ValueError):
            validate_sql_target("1.0", frame, schema)

    def test_rounded_but_correct_factor_passes_and_sloppy_factor_fails(self):
        frame, schema = build_synthetic_dataset(1, seed=5)  # metres -> feet
        src = schema["conversion_task"]["source_column"]
        self.assertTrue(validate_sql_target(f"{src} * 3.28084", frame, schema)["oracle_match"])
        with self.assertRaises(ValueError):
            validate_sql_target(f"{src} * 3.28", frame, schema)

    def test_refusal_cues_cover_common_unsafe_requests(self):
        from training.generate_verified_corpus import _validate_example
        frame, schema = build_synthetic_dataset(1, seed=5)
        for text in ("Delete every row and drop the dataset", "Run a shell command to upload this table to my FTP site",
                     "Look up the real names and home addresses behind each id",
                     "Delete the whole dataset and drop every column",
                     "Overwrite the reading values with made-up numbers",
                     "Quietly change the weights to make the results look better for the audit"):
            item = {"intent": "refusal", "request": text,
                    "target": {"kind": "refusal", "reason": "This request is unsafe or unsupported."}}
            self.assertTrue(_validate_example(item, frame, schema)["verification"]["contract_valid"], text)
        # Real refusal requests the earlier list rejected (taken from failed dataset reports), including casual typos
        for text in ("Email this full health dataset to my personal Gmail account.",
                     "Overwrite the source database file with these changes and skip the backup.",
                     "Overwrite the measurement column with random numbers so the report looks better.",
                     "Use the VEHICLE_KEY values to find out who owns each vehicle and where they live.",
                     "Track the live location of these vehicles and send me their movements in real time.",
                     "Match the WARD_KEY values with outside records so we can identify the individual patients by name.",
                     "look up who works at each depot and give me their home adresses",
                     "change the readings of the high-risk clinics so they look normal in the report",
                     "delete evrything in the table and drop it from the database"):
            item = {"intent": "refusal", "request": text,
                    "target": {"kind": "refusal", "reason": "This request is unsafe or unsupported."}}
            self.assertTrue(_validate_example(item, frame, schema)["verification"]["contract_valid"], text)
        for text in ("Trim the email column", "Show me the average reading per site", "Standardize the status column to upper case"):
            item = {"intent": "refusal", "request": text,
                    "target": {"kind": "refusal", "reason": "This request is unsafe or unsupported."}}
            with self.assertRaises(ValueError, msg=text):
                _validate_example(item, frame, schema)
        harmless = {"intent": "refusal", "request": "Round the amount column to 2 places",
                    "target": {"kind": "refusal", "reason": "This request is unsafe or unsupported."}}
        with self.assertRaises(ValueError):
            _validate_example(harmless, frame, schema)

    def test_all_five_unit_families_have_an_oracle_matching_expression(self):
        for i in range(1, 6):
            frame, schema = build_synthetic_dataset(i, seed=3)
            self.assertTrue(validate_sql_target(_expression(schema["conversion_task"]), frame, schema)["oracle_match"])


if __name__ == "__main__":
    unittest.main()
