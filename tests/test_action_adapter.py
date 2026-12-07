"""Tests for JSON upload, formula columns and the model-action adapter."""
import io
import json
import unittest

import pandas as pd

from core.code_export import generate_python_script, generate_sql_script
from core.formula import evaluate_formula, quote_known_columns, validate_formula
from core.ops import apply_op, generate_sql_for_op
from core.profiler import load_dataset_from_file
from core.schema import OpType, PipelinePlan, PipelineStep, TransformOp
from llm.action_adapter import ACTION_SYSTEM_PROMPT, build_action_messages, parse_action, run_inspection


def formula_op(expression, new_column="out"):
    return TransformOp(op_type=OpType.ENGINEER_FEATURE, params={
        "new_column": new_column, "expression_type": "formula", "expression": expression})


class TestJsonUpload(unittest.TestCase):
    def load(self, text, name="data.json"):
        return load_dataset_from_file(io.BytesIO(text.encode("utf-8")), name)

    def test_list_of_records_and_nested_objects_are_flattened(self):
        df = self.load('[{"id": 1, "address": {"city": "Oslo"}}, {"id": 2, "address": {"city": "Rome"}}]')
        self.assertEqual(list(df.columns), ["id", "address.city"])
        self.assertEqual(df["address.city"].tolist(), ["Oslo", "Rome"])

    def test_wrapped_list_and_column_oriented_json(self):
        self.assertEqual(len(self.load('{"data": [{"a": 1}, {"a": 2}], "meta": {"n": 2}}')), 2)
        self.assertEqual(self.load('{"a": [1, 2, 3], "b": [4, 5, 6]}')["b"].tolist(), [4, 5, 6])

    def test_json_lines_and_bom(self):
        self.assertEqual(len(self.load('{"a": 1}\n{"a": 2}\n', "rows.jsonl")), 2)
        self.assertEqual(len(self.load('{"a": 1}\n{"a": 2}\n', "rows.json")), 2)
        self.assertEqual(len(self.load("﻿" + '[{"a": 1}]')), 1)

    def test_values_stay_text_so_cleaning_can_see_them(self):
        df = self.load('[{"when": "2024-01-05", "zip": "00123"}]')
        self.assertEqual(df["zip"].iloc[0], "00123")
        self.assertEqual(df["when"].iloc[0], "2024-01-05")

    def test_empty_json_is_rejected(self):
        with self.assertRaises(ValueError):
            self.load("[]")


class TestFormula(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"ht_m": [1, 2, None], "qty": [3, 4, 5], "unit price": [1.5, 2.5, 3.0]},
                               index=[10, 20, 30])

    def test_evaluates_with_index_alignment_and_nulls(self):
        out, _ = apply_op(self.df, formula_op("ht_m * 3.28084", "ft"))
        self.assertAlmostEqual(out.loc[20, "ft"], 6.56168, places=5)
        self.assertTrue(pd.isna(out.loc[30, "ft"]))

    def test_integer_division_does_not_truncate(self):
        out, _ = apply_op(self.df, formula_op("qty / 2"))
        self.assertEqual(out["out"].tolist(), [1.5, 2.0, 2.5])

    def test_quoted_column_names_and_functions(self):
        out, _ = apply_op(self.df, formula_op('ROUND("unit price" * qty / 3, 2)'))
        self.assertEqual(out["out"].tolist(), [1.5, 3.33, 5.0])

    def test_unsafe_or_unknown_formulas_are_rejected(self):
        for bad in ["qty; DROP TABLE input", "load_extension('x')", "(SELECT 1)", "qty /* c */",
                    "qty -- c", "missing_col + 1", "", "((qty)", "qty)"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_formula(bad, self.df.columns)
        with self.assertRaises(ValueError):
            evaluate_formula(self.df, "readfile('x')")

    def test_bare_column_names_with_spaces_are_quoted(self):
        cols = [" Patient Full Name ", "Patient Weight (kg)", "Weight", "Systolic BP", "qty"]
        self.assertEqual(quote_known_columns("Patient Weight (kg) / 2", cols), '"Patient Weight (kg)" / 2')
        self.assertEqual(quote_known_columns("2 * Systolic BP + qty", cols), '2 * "Systolic BP" + qty')
        self.assertEqual(quote_known_columns('"Systolic BP" * 2', cols), '"Systolic BP" * 2')  # already quoted
        self.assertEqual(quote_known_columns("Weight + 1", cols), "Weight + 1")  # plain identifiers untouched

    def test_cast_to_a_numeric_type_is_allowed_but_nothing_else(self):
        df = pd.DataFrame({"Systolic BP": ["120", "130", None]})
        self.assertEqual(evaluate_formula(df, 'CAST("Systolic BP" AS REAL) * 2').dropna().tolist(), [240.0, 260.0])
        for bad in ('CAST("Systolic BP" AS BLOB)', '"Systolic BP" AS REAL', 'CAST("Systolic BP" AS REAL'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_formula(bad, df.columns)

    def test_python_and_sql_exports_match_live_result(self):
        step = PipelineStep(id="s1", title="Feet", op=formula_op("qty * 2 + ht_m", "x"))
        plan = PipelinePlan(steps=[step])
        namespace = {}
        exec(generate_python_script(plan), namespace)
        exported = namespace["run_pipeline"](self.df)
        live, _ = apply_op(self.df, step.op)
        pd.testing.assert_series_equal(exported["x"].reset_index(drop=True), live["x"].reset_index(drop=True),
                                       check_names=False)
        self.assertIn("qty * 2 + ht_m", generate_sql_script(plan))
        self.assertIn('AS "x"', generate_sql_for_op("t", step.op, list(self.df.columns)))


class TestActionAdapter(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"name": [" Ann ", "Bob  ", "cy"], "ht_m": [1.0, 2.0, 3.0]})

    def test_prompt_matches_training_format(self):
        from training.train_lora import ACTION_SYSTEM_PROMPT as TRAIN_PROMPT
        self.assertEqual(ACTION_SYSTEM_PROMPT, TRAIN_PROMPT)
        system, user = build_action_messages(self.df, "trim names")
        self.assertEqual(system["content"], ACTION_SYSTEM_PROMPT)
        payload = json.loads(user["content"])
        self.assertEqual(set(payload), {"dataset_id", "schema", "request"})  # no "intent": the model chooses it
        self.assertEqual(set(payload["schema"][0]), {"name", "dtype", "sample_values"})
        self.assertEqual(payload["schema"][0]["dtype"], "str")

    def test_training_records_use_the_same_prompt(self):
        from training.train_lora import load_jsonl_dataset
        record = load_jsonl_dataset("Training Data")[0]["messages"]
        self.assertEqual(record[0]["content"], ACTION_SYSTEM_PROMPT)
        self.assertEqual(set(json.loads(record[1]["content"])), {"dataset_id", "schema", "request"})

    def test_patch_becomes_a_card_for_a_real_op(self):
        result = parse_action({"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": ["name"]}}},
                              self.df, "trim names")
        self.assertEqual(result.kind, "patch")
        self.assertEqual(result.cards[0].op.op_type, OpType.TRIM_TEXT)
        self.assertEqual(result.cards[0].estimated_rows_affected, 2)

    def test_patch_with_unknown_column_op_or_no_effect_is_invalid(self):
        for action in (
            {"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": ["ghost"]}}},
            {"kind": "patch", "op": {"op_type": "custom_python", "params": {"code": "x"}}},
            {"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": ["ht_m"]}}},
        ):
            with self.subTest(action=action):
                self.assertEqual(parse_action(action, self.df).kind, "invalid")

    def test_model_dropping_header_whitespace_still_matches_the_column(self):
        df = pd.DataFrame({" Patient Full Name": ["linda smith", "David"], "Weight": [1, 2]})
        result = parse_action({"kind": "patch", "op": {"op_type": "standardize_case",
                              "params": {"columns": ["Patient Full Name"], "case": "upper"}}}, df, "upper case names")
        self.assertEqual(result.kind, "patch")
        self.assertEqual(result.cards[0].op.params["columns"], [" Patient Full Name"])
        out, _ = apply_op(df, result.cards[0].op)
        self.assertEqual(out[" Patient Full Name"].tolist(), ["LINDA SMITH", "DAVID"])
        self.assertEqual(parse_action({"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": ["ghost"]}}},
                                      df).kind, "invalid")

    def test_unknown_patch_params_are_dropped(self):
        result = parse_action({"kind": "patch", "op": {"op_type": "trim_text",
                               "params": {"columns": ["name"], "evil": "x"}}}, self.df)
        self.assertNotIn("evil", result.cards[0].op.params)

    def test_derive_column_becomes_formula_feature(self):
        result = parse_action({"kind": "derive_column", "new_column": "ht_ft", "expression": "ht_m * 3.28084"},
                              self.df, "convert")
        op = result.cards[0].op
        self.assertEqual((op.op_type, op.params["expression_type"]), (OpType.ENGINEER_FEATURE, "formula"))
        self.assertEqual(op.params["source_columns"], ["ht_m"])
        out, _ = apply_op(self.df, op)
        self.assertAlmostEqual(out["ht_ft"].iloc[2], 9.84252, places=5)

    def test_derive_column_repairs_unquoted_names_the_model_wrote(self):
        df = pd.DataFrame({"Systolic BP": [120.0, 130.0]})
        result = parse_action({"kind": "derive_column", "new_column": "double_bp",
                               "expression": "2 * CAST(Systolic BP AS REAL)"}, df, "double it")
        self.assertEqual(result.kind, "derive_column")
        self.assertEqual(result.cards[0].op.params["expression"], '2 * CAST("Systolic BP" AS REAL)')

    def test_derive_column_rejects_bad_formulas_and_overwrites(self):
        for action in (
            {"kind": "derive_column", "new_column": "x", "expression": "ghost * 2"},
            {"kind": "derive_column", "new_column": "x", "expression": "ht_m; DROP TABLE input"},
            {"kind": "derive_column", "new_column": "ht_m", "expression": "ht_m * 2"},
            {"kind": "derive_column", "new_column": "", "expression": "ht_m * 2"},
        ):
            with self.subTest(action=action):
                self.assertEqual(parse_action(action, self.df).kind, "invalid")

    def test_messages_inspection_and_garbage(self):
        clar = parse_action({"kind": "clarification", "question": "Which cleanup do you want?"}, self.df)
        self.assertEqual((clar.kind, clar.cards), ("clarification", []))
        self.assertEqual(parse_action({"kind": "refusal", "reason": "That would delete all data."}, self.df).kind,
                         "refusal")
        insp = parse_action({"kind": "inspection", "query": {"op": "column_stats", "column": "ht_m"}}, self.df)
        self.assertEqual(insp.kind, "inspection")
        self.assertIn("mean", run_inspection(self.df, insp.inspection).index)
        self.assertEqual(len(run_inspection(self.df, {"op": "describe"})), 2)
        for bad in ("not json", None, {"kind": "mystery"}, {"kind": "inspection", "query": {"op": "drop"}},
                    {"kind": "inspection", "query": {"op": "column_stats", "column": "ghost"}},
                    {"kind": "clarification", "question": "?"}):
            with self.subTest(bad=bad):
                self.assertEqual(parse_action(bad, self.df).kind, "invalid")

    def test_json_text_in_code_fence_is_accepted(self):
        text = '```json\n{"kind": "refusal", "reason": "That would delete all data."}\n```'
        self.assertEqual(parse_action(text, self.df).kind, "refusal")


class TestUnitConversionTable(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"weight_kg": [50.0, 80.0], "temp_c": [0.0, 100.0], "Systolic BP": [120.0, 130.0]})

    def derive(self, column, new_col, expr, request):
        return parse_action({"kind": "derive_column", "new_column": new_col, "expression": expr},
                            self.df, request)

    def test_exact_constant_is_confirmed(self):
        result = self.derive("weight_kg", "weight_lb", "weight_kg * 2.20462", "convert weight to pounds")
        self.assertIn("matches the conversion table", result.cards[0].measured_impact)
        self.assertEqual(result.cards[0].op.params["expression"], "weight_kg * 2.20462")

    def test_slightly_wrong_constant_is_corrected(self):
        result = self.derive("weight_kg", "weight_lb", "weight_kg * 2.2", "convert weight to pounds")
        op = result.cards[0].op
        self.assertIn("Corrected", result.cards[0].measured_impact)
        out, _ = apply_op(self.df, op)
        self.assertAlmostEqual(out["weight_lb"].iloc[0], 110.231131, places=3)

    def test_temperature_offset_conversion(self):
        result = self.derive("temp_c", "temp_f", "temp_c * 1.8 + 30", "show temperature in fahrenheit")
        out, _ = apply_op(self.df, result.cards[0].op)
        self.assertEqual(out["temp_f"].round(4).tolist(), [32.0, 212.0])

    def test_unrelated_formulas_are_left_alone(self):
        result = self.derive("Systolic BP", "double_bp", '"Systolic BP" * 2', "double the blood pressure")
        self.assertEqual(result.cards[0].op.params["expression"], '"Systolic BP" * 2')
        self.assertNotIn("conversion table", result.cards[0].measured_impact)
        far = self.derive("weight_kg", "x", "weight_kg * 5", "convert weight to pounds")  # not a near miss
        self.assertEqual(far.cards[0].op.params["expression"], "weight_kg * 5")


if __name__ == "__main__":
    unittest.main()
