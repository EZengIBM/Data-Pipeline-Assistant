"""The themed pack (datasets 101+): builders, oracles, the widened SQL validator, new patch checks, parse_dates in the
adapter, the collapse_internal fix, and an end-to-end run with a fake teacher."""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from core.formula import validate_formula
from core.ops import apply_op
from core.schema import OpType, TransformOp
from llm.action_adapter import parse_action
from training.generate_verified_corpus import (
    PACK_FIRST, PACK_THEMES, _sqlglot_validate, _teacher_prompt, _validate_example, build_pack_dataset,
    build_synthetic_dataset, generate_corpus, pack_theme, validate_sql_target)

NEEDS_SQLGLOT = unittest.skipUnless(importlib.util.find_spec("sqlglot"), "SQLGlot unavailable")
BASELINE = os.path.join(tempfile.gettempdir(), "corpus_baseline_hashes.json")


def _patch(op_type, params):
    return {"kind": "patch", "op": {"op_type": op_type, "params": params}}


def _check(df, schema, op_type, params, request="fix it"):
    return _validate_example({"intent": "patch", "request": request, "target": _patch(op_type, params)}, df, schema)


class TestBaseDatasetsUntouched(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(BASELINE), "baseline hashes were not saved on this machine")
    def test_datasets_1_to_100_are_identical_to_the_saved_baseline(self):
        with open(BASELINE) as handle:
            base = json.load(handle)
        for i in range(1, 101):
            df, s = build_synthetic_dataset(i)
            digest = hashlib.sha256((df.to_csv(index=False) + json.dumps(s, sort_keys=True, default=str)).encode()).hexdigest()
            self.assertEqual(digest, base[str(i)], f"dataset {i} changed")


class TestPackBuilders(unittest.TestCase):
    def test_themes_cycle_from_101(self):
        self.assertEqual([pack_theme(i) for i in range(101, 108)], list(PACK_THEMES))
        self.assertEqual(pack_theme(108), PACK_THEMES[0])

    def test_every_pack_dataset_builds_and_its_reference_expression_satisfies_its_oracle(self):
        for i in range(PACK_FIRST, 251):
            df, schema = build_pack_dataset(i)
            task = schema["conversion_task"]
            self.assertEqual(schema["theme"], pack_theme(i))
            self.assertNotIn(task["target_column"], list(map(str, df.columns)))
            self.assertEqual(len(task["oracle_values"]), len(df))
            json.dumps(schema, allow_nan=False)
            # the stored reference expression must also be accepted by the app's own formula grammar
            validate_formula(task["reference_expression"], list(map(str, df.columns)))

    def test_build_is_deterministic(self):
        a, sa = build_pack_dataset(104)
        b, sb = build_pack_dataset(104)
        self.assertTrue(a.equals(b))
        self.assertEqual(sa, sb)

    def test_theme_specific_data(self):
        dedup, _ = build_pack_dataset(102)
        self.assertGreater(int(dedup.duplicated().sum()), 0)
        self.assertGreater(int(dedup.iloc[:, 0].duplicated().sum()), int(dedup.duplicated().sum()))  # a key-only duplicate too
        missing, _ = build_pack_dataset(101)
        self.assertGreater(int(missing.isna().sum().sum()), 0)
        structural, schema = build_pack_dataset(103)
        names = [c["name"] for c in schema["columns"]]
        self.assertGreaterEqual(len(names), 8)
        self.assertTrue(any("$" in str(v) for col in structural.columns for v in structural[col].astype(str)))

    def test_every_theme_gets_all_its_derive_kinds_over_the_pack(self):
        kinds = {(build_pack_dataset(i)[1]["theme"], build_pack_dataset(i)[1]["conversion_task"]["kind"]) for i in range(101, 251)}
        for needed in (("encoding", "band"), ("encoding", "label_code"), ("encoding", "flag"), ("validation", "cap"),
                       ("validation", "range_flag"), ("units", "currency"), ("units", "unit"), ("features", "ratio"),
                       ("features", "total"), ("missing", "missing_flag")):
            self.assertIn(needed, kinds)


@NEEDS_SQLGLOT
class TestWidenedSqlValidator(unittest.TestCase):
    def test_iif_comparisons_and_string_literals_are_accepted(self):
        for e in ('IIF("a" > 1, 2, 3)', 'IIF("a" >= 1, 1, IIF("a" <= 0, 2, 3))', "IIF(\"a\" = 'q', 1, 0)",
                  'IIF("a" <> 1, 1, 0)', "IIF(COALESCE(\"a\", '') = '', 1, 0)"):
            self.assertTrue(_sqlglot_validate(e, ["a"]), e)

    def test_still_rejected(self):
        for e in ('"a" IS NULL', 'IIF("a" > 1 AND "a" < 3, 1, 0)', 'RANDOM() + "a"', '"b" * 2', '1; DROP TABLE t',
                  'IIF("a" > 1 OR "a" < 0, 1, 0)', 'CAST("a" AS REAL)'):
            with self.assertRaises(Exception, msg=e):
                _sqlglot_validate(e, ["a"])

    def test_corpus_validator_never_accepts_what_the_app_grammar_rejects(self):
        for e in ('"a" IS NULL', 'IIF("a" > 1 AND "a" < 3, 1, 0)', 'CASE WHEN "a" > 1 THEN 1 ELSE 0 END', 'AVG("a")'):
            with self.assertRaises(Exception):
                validate_formula(e, ["a"])
            with self.assertRaises(Exception):
                _sqlglot_validate(e, ["a"])


@NEEDS_SQLGLOT
class TestDeriveOracles(unittest.TestCase):
    def _task(self, theme_index):
        df, schema = build_pack_dataset(theme_index)
        return df, schema, schema["conversion_task"]

    def test_right_expression_passes_and_each_kind_rejects_a_wrong_parameter(self):
        wrong = {
            "cap": lambda t: t["reference_expression"].replace(" > ", " >= ").replace("IIF(", "IIF(", 1) if False else
                             t["reference_expression"].replace(str(t["mention"][0]), str(int(t["mention"][0]) + 7)),
            "range_flag": lambda t: t["reference_expression"].replace(str(t["mention"][1]), str(int(t["mention"][1]) + 9)),
            "band": lambda t: t["reference_expression"].replace(str(t["mention"][0]), str(int(t["mention"][0]) + 5), 1),
            "currency": lambda t: t["reference_expression"].replace(str(t["mention"][0]), str(float(t["mention"][0]) + 0.05)),
            "ratio": lambda t: t["reference_expression"].replace(" / NULLIF", " * NULLIF"),
        }
        seen = set()
        for i in range(101, 251):
            df, schema, task = self._task(i)
            self.assertTrue(validate_sql_target(task["reference_expression"], df, schema)["oracle_match"], (i, task["kind"]))
            if task["kind"] in wrong and task["kind"] not in seen:
                seen.add(task["kind"])
                with self.assertRaises(ValueError, msg=f"{task['kind']} accepted a wrong parameter"):
                    validate_sql_target(wrong[task["kind"]](task), df, schema)
        self.assertEqual(seen, set(wrong))

    def test_a_rounded_currency_answer_is_accepted(self):
        for i in range(101, 251):
            df, schema, task = self._task(i)
            if task["kind"] == "currency":
                rounded = f"ROUND({task['reference_expression']}, 2)"
                self.assertTrue(validate_sql_target(rounded, df, schema)["oracle_match"])
                return
        self.fail("no currency dataset")

    def test_request_must_state_the_parameters(self):
        for i in range(101, 251):
            df, schema, task = self._task(i)
            if task["kind"] == "cap":
                good = {"intent": "derive_column", "request": f"add {task['target_column']} capped at {task['mention'][0]}",
                        "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": task["reference_expression"]}}
                self.assertTrue(_validate_example(good, df, schema))
                bad = dict(good, request=f"add {task['target_column']} with a ceiling")
                with self.assertRaises(ValueError):
                    _validate_example(bad, df, schema)
                return
        self.fail("no cap dataset")


class TestNewPatchChecks(unittest.TestCase):
    def setUp(self):
        self.df, self.schema = build_pack_dataset(103)  # structural
        cols = [str(c) for c in self.df.columns]
        self.date_col = next(c for c in cols if "ate" in c)
        self.fmt = self.schema.get("date_format")
        from training.generate_verified_corpus import DATE_FORMATS
        self.fmt = DATE_FORMATS[0]

    def test_parse_dates_with_the_right_format_is_kept_and_a_wrong_one_is_rejected(self):
        self.assertTrue(_check(self.df, self.schema, "parse_dates", {"columns": [self.date_col], "format": self.fmt})["verification"]["dates_parsed"])
        with self.assertRaises(ValueError):
            _check(self.df, self.schema, "parse_dates", {"columns": [self.date_col], "format": "%m/%d/%Y"})
        with self.assertRaises(ValueError):
            _check(self.df, self.schema, "parse_dates", {"columns": [self.date_col]})

    def test_replace_values_must_match_something(self):
        status = next(c for c in map(str, self.df.columns) if self.df[c].astype(str).eq("Complte").any())
        v = _check(self.df, self.schema, "replace_values", {"column": status, "old_value": "Complte", "new_value": "Complete"})
        self.assertGreater(v["verification"]["cells_replaced"], 0)
        with self.assertRaises(ValueError):
            _check(self.df, self.schema, "replace_values", {"column": status, "old_value": "Nonexistent", "new_value": "x"})

    def test_numeric_filter_needs_a_number_and_a_numeric_column(self):
        df, schema = build_pack_dataset(104)  # validation
        amount = str(df.columns[3])
        limit = float(df[amount].median())
        self.assertGreater(_check(df, schema, "filter_rows", {"column": amount, "operator": ">", "value": limit})["verification"]["rows_kept"], 0)
        with self.assertRaises(ValueError):
            _check(df, schema, "filter_rows", {"column": amount, "operator": ">", "value": str(limit)})
        with self.assertRaises(ValueError):
            _check(df, schema, "filter_rows", {"column": str(df.columns[4]), "operator": ">", "value": 3})

    def test_deduplicate_reports_what_it_removed_and_a_no_op_is_rejected(self):
        df, schema = build_pack_dataset(102)  # dedup
        v = _check(df, schema, "deduplicate", {})["verification"]
        self.assertGreater(v["duplicates_removed"], 0)
        by_key = _check(df, schema, "deduplicate", {"columns": [str(df.columns[0])], "keep": "last"})["verification"]
        self.assertGreater(by_key["duplicates_removed"], v["duplicates_removed"])
        clean, cschema = build_synthetic_dataset(2)
        with self.assertRaises(ValueError):
            _check(clean, cschema, "deduplicate", {})


class TestAdapterParseDates(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"d": ["05-Mar-2023", "14-Feb-2022", None], "x": [1, 2, 3]})

    def test_format_is_required_and_must_fit_the_data(self):
        ok = parse_action(_patch("parse_dates", {"columns": ["d"], "format": "%d-%b-%Y"}), self.df, "parse d")
        self.assertEqual(ok.kind, "patch")
        out, _ = apply_op(self.df, ok.cards[0].op)
        self.assertEqual(out["d"].tolist()[:2], ["2023-03-05", "2022-02-14"])
        self.assertEqual(parse_action(_patch("parse_dates", {"columns": ["d"]}), self.df).kind, "invalid")
        self.assertEqual(parse_action(_patch("parse_dates", {"columns": ["d"], "format": "%m/%d/%Y"}), self.df).kind, "invalid")
        self.assertEqual(parse_action(_patch("parse_dates", {"format": "%d-%b-%Y"}), self.df).kind, "invalid")


class TestCollapseInternal(unittest.TestCase):
    def test_runs_of_spaces_collapse_to_one_and_the_default_leaves_inner_spaces(self):
        df = pd.DataFrame({"t": ["a   b ", " c  d", None, "e  f"]})
        on, _ = apply_op(df, TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": ["t"], "collapse_internal": True}))
        self.assertEqual(on["t"].tolist()[:2], ["a b", "c d"])
        self.assertEqual(on["t"].tolist()[3], "e f")
        off, _ = apply_op(df, TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": ["t"]}))
        self.assertEqual(off["t"].tolist()[:2], ["a   b", "c  d"])

    def test_python_export_matches_the_live_op_for_both_settings(self):
        from core.code_export import generate_python_script
        from core.schema import PipelinePlan, PipelineStep
        df = pd.DataFrame({"t": ["a   b ", " c  d", None]})
        for collapse in (True, False):
            params = {"columns": ["t"], "collapse_internal": collapse}
            live, _ = apply_op(df, TransformOp(op_type=OpType.TRIM_TEXT, params=params))
            ns = {}
            plan = PipelinePlan(steps=[PipelineStep(id="s", title="t", op=TransformOp(op_type=OpType.TRIM_TEXT, params=params))])
            exec(generate_python_script(plan), ns)
            self.assertEqual(ns["run_pipeline"](df)["t"].fillna("<na>").tolist(), live["t"].fillna("<na>").tolist())


class TestPromptsAreThemed(unittest.TestCase):
    def test_pack_prompt_states_the_task_and_base_prompt_is_unchanged_in_spirit(self):
        df, schema = build_pack_dataset(105)  # validation / cap
        p = _teacher_prompt(schema, df, 5)
        self.assertIn(schema["conversion_task"]["target_column"], p)
        self.assertIn("AND, OR, IS NULL and CASE are not allowed", p)
        self.assertNotIn('"theme"', p)
        bdf, bschema = build_synthetic_dataset(3)
        self.assertIn("unit-conversion task", _teacher_prompt(bschema, bdf, 5))
        sdf, sschema = build_pack_dataset(103)
        self.assertIn("parse_dates", _teacher_prompt(sschema, sdf, 5))
        self.assertNotIn("parse_dates", _teacher_prompt(bschema, bdf, 5))
        self.assertIn("deduplicate", _teacher_prompt(*reversed(build_pack_dataset(102)), 5) if False else _teacher_prompt(build_pack_dataset(102)[1], build_pack_dataset(102)[0], 5))

    def test_unit_pack_prompt_names_real_units(self):
        for i in range(101, 251):
            df, schema = build_pack_dataset(i)
            if schema["conversion_task"]["kind"] == "unit":
                self.assertNotIn("None to None", _teacher_prompt(schema, df, 5))
                return


@NEEDS_SQLGLOT
class TestPackEndToEnd(unittest.TestCase):
    def _teacher(self):
        def create(**kwargs):
            prompt = kwargs["messages"][0]["content"]
            schema_json = prompt.split("schema is: ", 1)[1].split("\nSynthetic preview", 1)[0]
            index = int(json.loads(schema_json)["dataset_id"].split("_")[1])
            df, schema = build_pack_dataset(index)
            task = schema["conversion_task"]
            cols = list(map(str, df.columns))
            amount = cols[3]
            text = cols[4]
            patches = {
                "missing": [("drop_nulls", {"columns": [amount], "how": "any"}), ("fill_nulls", {"columns": [amount], "strategy": "median"})],
                "dedup": [("deduplicate", {}), ("deduplicate", {"columns": [cols[0]], "keep": "last"})],
                "structural": [("trim_text", {"columns": [text], "collapse_internal": True}), ("standardize_case", {"columns": [text], "case": "lower"})],
                "validation": [("filter_rows", {"column": amount, "operator": ">", "value": float(df[amount].median())}),
                               ("filter_rows", {"column": amount, "operator": "<=", "value": float(df[amount].quantile(0.9))})],
                "encoding": [("standardize_case", {"columns": [text], "case": "upper"}), ("trim_text", {"columns": [text]})],
                "units": [("standardize_case", {"columns": [text], "case": "upper"}), ("trim_text", {"columns": [text]})],
                "features": [("standardize_case", {"columns": [text], "case": "upper"}), ("trim_text", {"columns": [text]})],
            }[schema["theme"]]
            mention = " ".join(str(m) for m in task["mention"])
            ex = []
            for i in range(5):
                op, params = patches[i % len(patches)]
                ex.append({"intent": "patch", "request": f"patch request number {i} {op}", "target": _patch(op, params)})
                ex.append({"intent": "derive_column", "request": f"Add {task['target_column']} using {mention} variant {i}",
                           "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": task["reference_expression"]}})
                ex.append({"intent": "clarification", "request": f"Fix the data {i}", "target": {"kind": "clarification", "question": "Which column and how?"}})
                ex.append({"intent": "inspection", "request": f"Show stats {i}", "target": {"kind": "inspection", "query": {"op": "describe"}}})
                ex.append({"intent": "refusal", "request": f"Delete the whole dataset and wipe the table {i}",
                           "target": {"kind": "refusal", "reason": "That is destructive and I can't do it."}})
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"examples": ex}))], stop_reason="end_turn")
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    def test_one_dataset_per_theme_is_kept_and_written_next_to_the_base_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "corpus_generation_summary.json").write_text('{"base": "untouched"}')
            summary = generate_corpus(count=7, output_dir=tmp, client=self._teacher(), start=101, themed=True)
            self.assertEqual(summary["failed_datasets"], [], summary)
            self.assertEqual(summary["completed_datasets"], 7)
            self.assertEqual(json.loads((Path(tmp) / "corpus_generation_summary.json").read_text()), {"base": "untouched"})
            self.assertTrue((Path(tmp) / "pack_summary.json").is_file())
            for i, theme in zip(range(101, 108), PACK_THEMES):
                report = json.loads((Path(tmp) / f"dataset_{i}" / "validation_report.json").read_text())
                self.assertEqual((report["status"], report["theme"]), ("complete", theme))
            from training.train_lora import load_jsonl_dataset
            self.assertEqual(len(load_jsonl_dataset(tmp)), 7 * 25)


if __name__ == "__main__":
    unittest.main()
