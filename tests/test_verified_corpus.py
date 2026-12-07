"""Offline unit tests for synthetic-corpus schema and independent validators."""
import importlib.util
import unittest

from training.generate_verified_corpus import build_synthetic_dataset, _validate_example, ALIASES


class VerifiedCorpusTests(unittest.TestCase):
    def test_schema_variation_and_known_oracle(self):
        frames = []
        for i in range(1, 11):
            frame, schema = build_synthetic_dataset(i, seed=17)
            frames.append(tuple(frame.columns))
            task = schema["conversion_task"]
            self.assertEqual(len(frame), len(task["oracle_values"]))
            self.assertNotIn(task["target_column"], frame.columns)
        self.assertGreaterEqual(len(set(frames)), 5)
        self.assertIn("wt", ALIASES["kg"])
        self.assertIn("Weight (kg)", ALIASES["kg"])

    def test_patch_is_executed_against_synthetic_frame(self):
        frame, schema = build_synthetic_dataset(1, seed=7)
        frame.iloc[0, 2] = " A "
        example = {"intent": "patch", "request": "Clean up this text field", "target": {
            "kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": [str(frame.columns[2])]}}
        }}
        validated = _validate_example(example, frame, schema)
        self.assertTrue(validated["verification"]["executed"])
        self.assertEqual(validated["verification"]["rows_after"], len(frame))
        no_op = {"intent": "patch", "request": "Trim field", "target": {
            "kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": [str(frame.columns[0])]}}
        }}
        with self.assertRaises(ValueError):
            _validate_example(no_op, frame, schema)

    @unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot unavailable in offline environment")
    def test_sql_target_matches_independent_conversion_oracle(self):
        from training.generate_verified_corpus import validate_sql_target
        frame, schema = build_synthetic_dataset(1, seed=23)
        task = schema["conversion_task"]
        multiplier = {"kg": 2.2046226218, "km": 0.6213711922, "l": 0.2641720524, "m": 3.280839895}.get(task["source_unit"])
        expression = (f'"{task["source_column"]}" * {multiplier}' if multiplier is not None
                      else f'"{task["source_column"]}" * 9 / 5 + 32')
        check = validate_sql_target(expression, frame, schema)
        self.assertTrue(check["oracle_match"])
        with self.assertRaises(ValueError):
            validate_sql_target(f'"{task["source_column"]}" * 999', frame, schema)
        with self.assertRaises(ValueError):
            validate_sql_target(f'RANDOM() + "{task["source_column"]}"', frame, schema)

    @unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot unavailable in offline environment")
    def test_sql_validator_rejects_statement_and_unknown_column(self):
        from training.generate_verified_corpus import _sqlglot_validate
        with self.assertRaises(Exception):
            _sqlglot_validate('1; DROP TABLE sample', ["x"])
        with self.assertRaises(Exception):
            _sqlglot_validate('missing_column * 2', ["x"])
        with self.assertRaises(Exception):
            _sqlglot_validate('CAST(x AS REAL)', ["x"])
        self.assertTrue(_sqlglot_validate('ROUND(x, 2)', ["x"]))


if __name__ == "__main__":
    unittest.main()
