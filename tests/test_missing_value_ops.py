"""drop_nulls / fill_nulls / filter_rows(is_null, is_not_null): the model adapter, the live op, both exports, and the
corpus generator's checks for them."""
import importlib.util
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from core.code_export import generate_python_script, generate_sql_script
from core.ops import apply_op, generate_sql_for_op
from core.schema import OpType, PipelinePlan, PipelineStep, TransformOp
from llm.action_adapter import build_action_messages, parse_action
from training.generate_verified_corpus import (
    _json_safe, _teacher_prompt, _validate_example, build_synthetic_dataset, generate_corpus)

NEEDS_SQLGLOT = unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot unavailable")


def _frame():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "price": ["10", None, "N/A", "7.5", "-", "20"],
        "qty": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan],
    })


def _patch(op_type, params):
    return {"kind": "patch", "op": {"op_type": op_type, "params": params}}


class TestAdapterAcceptsMissingValueOps(unittest.TestCase):
    def setUp(self):
        self.df = _frame()

    def test_drop_nulls_becomes_a_card_that_removes_the_empty_rows(self):
        result = parse_action(_patch("drop_nulls", {"columns": ["qty"], "how": "any"}), self.df, "remove rows with empty qty")
        self.assertEqual(result.kind, "patch")
        out, _ = apply_op(self.df, result.cards[0].op)
        self.assertEqual(out["id"].tolist(), [1, 2, 4, 5])
        self.assertEqual(result.cards[0].estimated_rows_affected, 2)

    def test_drop_nulls_without_columns_is_refused_rather_than_checking_every_column(self):
        self.assertEqual(parse_action(_patch("drop_nulls", {}), self.df).kind, "invalid")
        self.assertEqual(parse_action(_patch("drop_nulls", {"columns": ["qty"], "how": "some"}), self.df).kind, "invalid")

    def test_fill_nulls_needs_columns_a_known_strategy_and_a_value(self):
        ok = parse_action(_patch("fill_nulls", {"columns": ["qty"], "strategy": "median"}), self.df, "fill qty")
        self.assertEqual(ok.kind, "patch")
        out, _ = apply_op(self.df, ok.cards[0].op)
        self.assertEqual(out["qty"].tolist(), [1.0, 2.0, 3.0, 4.0, 5.0, 3.0])
        for params in ({"strategy": "median"}, {"columns": ["qty"], "strategy": "guess"}, {"columns": ["qty"], "strategy": "value"}):
            with self.subTest(params=params):
                self.assertEqual(parse_action(_patch("fill_nulls", params), self.df).kind, "invalid")

    def test_is_null_filters_are_valid_operators_but_unknown_ones_are_not(self):
        ok = parse_action(_patch("filter_rows", {"column": "price", "operator": "is_not_null"}), self.df, "keep priced rows")
        self.assertEqual(ok.kind, "patch")
        bad = parse_action(_patch("filter_rows", {"column": "price", "operator": "remove_rows"}), self.df)
        self.assertEqual(bad.kind, "invalid")

    def test_remove_rows_op_the_model_invented_stays_invalid(self):
        self.assertEqual(parse_action(_patch("remove_rows", {"column": "price", "operator": "is_null"}), self.df).kind, "invalid")


class TestIsNullFilterOp(unittest.TestCase):
    def test_placeholder_text_counts_as_missing_but_zero_does_not(self):
        df = pd.DataFrame({"v": ["5", "N/A", "?", " - ", "", None, "0", "none", "NA"]})
        keep, _ = apply_op(df, TransformOp(op_type=OpType.FILTER_ROWS, params={"column": "v", "operator": "is_not_null"}))
        self.assertEqual(keep["v"].tolist(), ["5", "0"])
        gone, _ = apply_op(df, TransformOp(op_type=OpType.FILTER_ROWS, params={"column": "v", "operator": "is_null"}))
        self.assertEqual(len(gone), 7)

    def test_existing_operators_are_unchanged(self):
        df = pd.DataFrame({"v": [1, 2, 3]})
        out, _ = apply_op(df, TransformOp(op_type=OpType.FILTER_ROWS, params={"column": "v", "operator": ">", "value": 1}))
        self.assertEqual(out["v"].tolist(), [2, 3])


class TestExportsAgreeWithTheLiveOp(unittest.TestCase):
    """The live op, the exported Python and the exported SQL must keep the same rows."""

    def _plan(self, op_type, params):
        return PipelinePlan(steps=[PipelineStep(id="s1", title="t", op=TransformOp(op_type=op_type, params=params))])

    def test_python_export_matches_for_is_null_and_is_not_null(self):
        for operator in ("is_null", "is_not_null"):
            with self.subTest(operator=operator):
                params = {"column": "price", "operator": operator}
                live, _ = apply_op(_frame(), TransformOp(op_type=OpType.FILTER_ROWS, params=params))
                ns = {}
                exec(generate_python_script(self._plan(OpType.FILTER_ROWS, params)), ns)
                self.assertEqual(ns["run_pipeline"](_frame())["id"].tolist(), live["id"].tolist())

    def test_sql_export_matches_for_is_null_and_is_not_null(self):
        for operator in ("is_null", "is_not_null"):
            with self.subTest(operator=operator):
                params = {"column": "price", "operator": operator}
                live, _ = apply_op(_frame(), TransformOp(op_type=OpType.FILTER_ROWS, params=params))
                con = sqlite3.connect(":memory:")
                try:
                    _frame().to_sql("t", con, index=False)
                    sql = generate_sql_for_op("t", TransformOp(op_type=OpType.FILTER_ROWS, params=params), ["id", "price", "qty"])
                    rows = [r[0] for r in con.execute(f"SELECT id FROM ({sql}) ORDER BY id")]
                finally:
                    con.close()
                self.assertEqual(rows, live["id"].tolist())

    def test_sql_script_export_filters_rows_and_gives_the_same_result_as_the_live_op(self):
        for operator in ("is_null", "is_not_null"):
            with self.subTest(operator=operator):
                params = {"column": "price", "operator": operator}
                script = generate_sql_script(self._plan(OpType.FILTER_ROWS, params), primary_table_name="t")
                view = script.split("CREATE VIEW", 1)[1].split(";", 1)[0]
                self.assertIn("WHERE", view)  # previously every filter step exported as an unfiltered SELECT *
                live, _ = apply_op(_frame(), TransformOp(op_type=OpType.FILTER_ROWS, params=params))
                con = sqlite3.connect(":memory:")
                try:
                    _frame().to_sql("t", con, index=False)
                    con.execute("CREATE VIEW" + view)
                    name = view.split()[0]
                    rows = [r[0] for r in con.execute(f"SELECT id FROM {name} ORDER BY id")]
                finally:
                    con.close()
                self.assertEqual(rows, live["id"].tolist())


class TestGapDatasets(unittest.TestCase):
    def test_default_datasets_are_not_changed_by_the_pack(self):
        a, sa = build_synthetic_dataset(7)
        b, sb = build_synthetic_dataset(7, with_gaps=False)
        self.assertTrue(a.equals(b))
        self.assertEqual(sa, sb)
        self.assertEqual(int(a.isna().sum().sum()), 0)

    def test_gap_dataset_has_nulls_but_keeps_columns_dtypes_and_the_conversion_source(self):
        for i in (1, 2, 3, 4, 5, 6):
            plain, _ = build_synthetic_dataset(i)
            gappy, schema = build_synthetic_dataset(i, with_gaps=True)
            self.assertEqual(list(plain.columns), list(gappy.columns))
            self.assertEqual(list(plain.dtypes.astype(str)), list(gappy.dtypes.astype(str)))
            source = schema["conversion_task"]["source_column"]
            self.assertTrue(plain[source].equals(gappy[source]))
            self.assertGreater(int(gappy.isna().sum().sum()), 0)
            json.dumps(schema, allow_nan=False)  # schema.json is written with allow_nan=False
            self.assertTrue(any(v is None for c in schema["columns"] for v in c["sample_values"]))

    def test_gap_dataset_is_deterministic(self):
        a, _ = build_synthetic_dataset(9, with_gaps=True)
        b, _ = build_synthetic_dataset(9, with_gaps=True)
        self.assertTrue(a.equals(b))

    def test_adapter_prompt_renders_missing_values_the_way_the_training_schema_does(self):
        df, schema = build_synthetic_dataset(2, with_gaps=True)
        user = json.loads(build_action_messages(df, "x")[1]["content"])
        self.assertEqual(user["schema"], schema["columns"])
        self.assertNotIn("NaN", build_action_messages(df, "x")[1]["content"])

    def test_json_safe_turns_every_missing_marker_into_null(self):
        self.assertEqual(_json_safe([1.5, float("nan"), None, "a", pd.NA]), [1.5, None, None, "a", None])

    def test_prompt_only_mentions_the_missing_value_ops_for_the_pack(self):
        df, schema = build_synthetic_dataset(3, with_gaps=True)
        self.assertIn("drop_nulls", _teacher_prompt(schema, df, 5, with_gaps=True))
        self.assertIn("fill_nulls", _teacher_prompt(schema, df, 5, with_gaps=True))
        self.assertNotIn("drop_nulls", _teacher_prompt(schema, df, 5))


class TestGeneratorChecksTheNewPatches(unittest.TestCase):
    def setUp(self):
        self.df, self.schema = build_synthetic_dataset(2, with_gaps=True)
        self.nulls = [str(c) for c in self.df.columns if self.df[c].isna().any()]
        self.clean = [str(c) for c in self.df.columns if not self.df[c].isna().any()]
        self.num_gap = next(c for c in self.nulls if pd.api.types.is_numeric_dtype(self.df[c]))
        self.text_gap = next(c for c in self.nulls if not pd.api.types.is_numeric_dtype(self.df[c]))

    def _check(self, op_type, params, request="fix the gaps"):
        return _validate_example({"intent": "patch", "request": request, "target": _patch(op_type, params)}, self.df, self.schema)

    def test_drop_nulls_is_kept_and_reports_how_many_rows_went(self):
        v = self._check("drop_nulls", {"columns": [self.num_gap], "how": "any"})["verification"]
        self.assertEqual(v["rows_dropped"], int(self.df[self.num_gap].isna().sum()))

    def test_drop_nulls_on_a_column_with_no_gaps_is_rejected_as_a_no_op(self):
        with self.assertRaises(ValueError):
            self._check("drop_nulls", {"columns": [self.clean[0]], "how": "any"})

    def test_drop_nulls_without_columns_or_with_a_bad_how_is_rejected(self):
        for params in ({}, {"columns": [self.num_gap], "how": "most"}):
            with self.assertRaises(ValueError):
                self._check("drop_nulls", params)

    def test_fill_nulls_is_kept_and_counts_the_cells_it_filled(self):
        v = self._check("fill_nulls", {"columns": [self.num_gap], "strategy": "median"})["verification"]
        self.assertEqual(v["cells_filled"], int(self.df[self.num_gap].isna().sum()))

    def test_fill_nulls_rejects_a_value_of_the_wrong_type_for_a_numeric_column(self):
        with self.assertRaises(ValueError):
            self._check("fill_nulls", {"columns": [self.num_gap], "strategy": "value", "value": "unknown"})

    def test_fill_nulls_accepts_a_matching_value_and_rejects_mean_on_text(self):
        self.assertTrue(self._check("fill_nulls", {"columns": [self.num_gap], "strategy": "value", "value": 0}))
        self.assertTrue(self._check("fill_nulls", {"columns": [self.text_gap], "strategy": "value", "value": "unknown"}))
        with self.assertRaises(ValueError):
            self._check("fill_nulls", {"columns": [self.text_gap], "strategy": "mean"})

    def test_fill_nulls_with_no_value_for_strategy_value_is_rejected(self):
        with self.assertRaises(ValueError):
            self._check("fill_nulls", {"columns": [self.num_gap], "strategy": "value"})

    def test_is_not_null_filter_is_kept_and_a_value_on_it_is_rejected(self):
        self.assertTrue(self._check("filter_rows", {"column": self.text_gap, "operator": "is_not_null"}))
        with self.assertRaises(ValueError):
            self._check("filter_rows", {"column": self.text_gap, "operator": "is_not_null", "value": "x"})

    def test_unknown_column_is_still_rejected(self):
        with self.assertRaises(ValueError):
            self._check("drop_nulls", {"columns": ["ghost"], "how": "any"})


@NEEDS_SQLGLOT
class TestMissingPackEndToEnd(unittest.TestCase):
    """A fake teacher answers the pack's prompt; only examples that pass the new checks are kept."""

    def _teacher(self, good=True):
        def create(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            schema = json.loads(prompt.split("schema is: ", 1)[1].split("\nSynthetic preview", 1)[0])
            df, full = build_synthetic_dataset(int(schema["dataset_id"].split("_")[1]), with_gaps=True)
            task = full["conversion_task"]
            gaps = [str(c) for c in df.columns if df[c].isna().any()]
            num = next(c for c in gaps if pd.api.types.is_numeric_dtype(df[c]))
            txt = next(c for c in gaps if not pd.api.types.is_numeric_dtype(df[c]))
            factor = {"kg": 2.2046226218, "m": 3.280839895, "km": 0.6213711922, "l": 0.2641720524}.get(task["source_unit"])
            expr = f'"{task["source_column"]}" * {factor}' if factor else f'"{task["source_column"]}" * 9 / 5 + 32'
            patches = [
                (f"Remove all entries with an empty or null {num}", "drop_nulls", {"columns": [num], "how": "any"}),
                (f"Fill the gaps in {num} with the median", "fill_nulls", {"columns": [num], "strategy": "median"}),
                (f"Keep only rows that have a {txt}", "filter_rows", {"column": txt, "operator": "is_not_null"}),
                (f"Drop the rows without a {num}", "drop_nulls", {"columns": [num], "how": "any"}),
                (f"Get rid of rows where {num} is blank", "drop_nulls", {"columns": [num], "how": "any"}),
            ]
            if not good:  # a drop on a column with no gaps changes nothing, so every patch is rejected
                clean = [str(c) for c in df.columns if not df[c].isna().any()][0]
                patches = [(f"{r} v{i}", "drop_nulls", {"columns": [clean], "how": "any"}) for i, (r, _, _) in enumerate(patches)]
            ex = [{"intent": "patch", "request": r + f" ({i})", "target": _patch(o, p)} for i, (r, o, p) in enumerate(patches)]
            for i in range(5):
                ex += [
                    {"intent": "derive_column", "request": f"Add {task['target_column']} from {task['source_column']} ({i})",
                     "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": expr}},
                    {"intent": "clarification", "request": f"Clean it up ({i})",
                     "target": {"kind": "clarification", "question": "Which column should be cleaned, and how?"}},
                    {"intent": "inspection", "request": f"Show the stats for {num} ({i})",
                     "target": {"kind": "inspection", "query": {"op": "column_stats", "column": num}}},
                    {"intent": "refusal", "request": f"Delete the whole dataset and wipe the table ({i})",
                     "target": {"kind": "refusal", "reason": "This is a destructive action I can't perform."}},
                ]
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"examples": ex}))], stop_reason="end_turn")
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    def test_pack_is_written_as_dataset_101_up_and_keeps_its_own_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "corpus_generation_summary.json").write_text('{"base": "untouched"}')
            summary = generate_corpus(count=2, output_dir=tmp, client=self._teacher(), start=101, with_gaps=True)
            self.assertEqual(summary["completed_datasets"], 2, summary)
            self.assertTrue((Path(tmp) / "dataset_101" / "verified_gold_targets.json").is_file())
            self.assertFalse((Path(tmp) / "dataset_001").exists())
            self.assertEqual(json.loads((Path(tmp) / "corpus_generation_summary.json").read_text()), {"base": "untouched"})
            self.assertTrue((Path(tmp) / "missing_pack_summary.json").is_file())
            targets = json.loads((Path(tmp) / "dataset_101" / "verified_gold_targets.json").read_text())
            ops = {t["target"]["op"]["op_type"] for t in targets if t["intent"] == "patch"}
            self.assertTrue({"drop_nulls", "fill_nulls"} <= ops, ops)
            sample = pd.read_csv(Path(tmp) / "dataset_101" / "sample.csv")
            self.assertGreater(int(sample.isna().sum().sum()), 0)

    def test_a_pack_dataset_whose_patches_do_nothing_fails_instead_of_being_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_corpus(count=1, output_dir=tmp, client=self._teacher(good=False), start=101, with_gaps=True)
            self.assertEqual(summary["completed_datasets"], 0)
            self.assertEqual(len(summary["failed_datasets"]), 1)

    def test_the_trainer_reads_pack_folders_next_to_the_base_ones(self):
        from training.train_lora import load_jsonl_dataset
        with tempfile.TemporaryDirectory() as tmp:
            generate_corpus(count=1, output_dir=tmp, client=self._teacher(), start=101, with_gaps=True)
            records = load_jsonl_dataset(tmp)
            self.assertEqual(len(records), 5 + 5 * 4)
            payload = json.loads(records[0]["messages"][1]["content"])
            self.assertTrue(any(v is None for c in payload["schema"] for v in c["sample_values"]))


if __name__ == "__main__":
    unittest.main()
