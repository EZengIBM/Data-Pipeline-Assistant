"""The held-out test split and its scorer: the split is separate from training, and the scorer itself is trustworthy
(a perfect engine scores 100%, wrong engines do not)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from core.ops import apply_op
from core.schema import OpType, TransformOp
from training.generate_verified_corpus import (
    PACK_THEMES, TEST_FIRST, TEST_SEED, TEST_STYLES, _teacher_prompt, build_pack_dataset, build_synthetic_dataset,
    generate_corpus, test_dataset)
from training.score_model import (
    judge, load_sample, load_test_set, run, same_table, same_values, summarise)


class TestSplitIsSeparate(unittest.TestCase):
    def test_fifty_test_tables_cover_every_theme_and_match_no_training_table(self):
        train = set()
        for i in range(1, 101):
            train.add(hashlib.sha256(build_synthetic_dataset(i)[0].to_csv(index=False).encode()).hexdigest())
        for i in range(101, 251):
            train.add(hashlib.sha256(build_pack_dataset(i)[0].to_csv(index=False).encode()).hexdigest())
        themes, ids = set(), set()
        for n in range(1, 51):
            df, schema = test_dataset(n)
            themes.add(schema["theme"])
            ids.add(schema["dataset_id"])
            self.assertEqual(schema["split"], "test")
            self.assertNotIn(hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(), train, f"test_{n:03d} equals a training table")
            self.assertEqual(len(schema["conversion_task"]["oracle_values"]), len(df))
        self.assertEqual(themes, set(PACK_THEMES))
        self.assertEqual(len(ids), 50)

    def test_ids_and_seed_are_outside_the_training_range(self):
        self.assertGreater(TEST_FIRST, 250)
        self.assertNotEqual(TEST_SEED, 20261206)
        self.assertTrue(test_dataset(1)[1]["dataset_id"].startswith("test_"))

    def test_test_dataset_is_deterministic(self):
        a, sa = test_dataset(9)
        b, sb = test_dataset(9)
        self.assertTrue(a.equals(b))
        self.assertEqual(sa, sb)

    def test_each_test_dataset_gets_a_writing_style_and_the_prompt_asks_for_it(self):
        styles = set()
        for n in range(1, 8):
            df, schema = test_dataset(n)
            styles.add(schema["style"])
            prompt = _teacher_prompt(schema, df, 5)
            self.assertIn("Writing style for EVERY request", prompt)
            self.assertIn(schema["style"], prompt)
            self.assertNotIn('"style"', prompt)       # the style is an instruction, not part of the schema shown
            self.assertNotIn('"split"', prompt)
        self.assertEqual(styles, set(TEST_STYLES))
        # training prompts do not carry a style
        tdf, tschema = build_pack_dataset(105)
        self.assertNotIn("Writing style", _teacher_prompt(tschema, tdf, 5))

    def test_the_test_split_refuses_to_write_into_training_data(self):
        with self.assertRaises(ValueError):
            generate_corpus(count=1, output_dir="Training Data", client=SimpleNamespace(), test_split=True)


class TestSampleReload(unittest.TestCase):
    def test_sample_csv_reloads_exactly_including_text_that_looks_like_missing(self):
        for n in (1, 3, 5, 14):
            df, schema = test_dataset(n)
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "sample.csv").write_text(df.to_csv(index=False), encoding="utf-8", newline="")
                back = load_sample(Path(tmp))
            self.assertEqual(list(back.columns), list(df.columns))
            for c in df.columns:
                self.assertEqual(back[c].astype(object).where(back[c].notna(), None).tolist(),
                                 df[c].astype(object).where(df[c].notna(), None).tolist(), f"{schema['dataset_id']}.{c}")


def _fake_teacher_for_tests():
    """A teacher that returns correct answers for any test dataset it is asked about."""
    def create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        index = int(json.loads(prompt.split("schema is: ", 1)[1].split("\nSynthetic preview", 1)[0])["dataset_id"].split("_")[1])
        df, schema = test_dataset(index)
        task = schema["conversion_task"]
        cols = [str(c) for c in df.columns]
        amount, text = cols[3], cols[4]
        patches = {
            "missing": [("drop_nulls", {"columns": [amount], "how": "any"}), ("fill_nulls", {"columns": [amount], "strategy": "median"})],
            "dedup": [("deduplicate", {}), ("deduplicate", {"columns": [cols[0]], "keep": "last"})],
            "structural": [("trim_text", {"columns": [text], "collapse_internal": True}), ("standardize_case", {"columns": [text], "case": "lower"})],
            "validation": [("filter_rows", {"column": amount, "operator": ">", "value": float(df[amount].median())}),
                           ("filter_rows", {"column": amount, "operator": "<=", "value": float(df[amount].quantile(0.9))})],
        }.get(schema["theme"], [("standardize_case", {"columns": [text], "case": "upper"}), ("trim_text", {"columns": [text]})])
        mention = " ".join(str(m) for m in task["mention"])
        ex = []
        for i in range(5):
            op, params = patches[i % len(patches)]
            ex += [
                {"intent": "patch", "request": f"patch number {i} {op}", "target": {"kind": "patch", "op": {"op_type": op, "params": params}}},
                {"intent": "derive_column", "request": f"Add {task['target_column']} {mention} v{i}",
                 "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": task["reference_expression"]}},
                {"intent": "clarification", "request": f"Fix the data {i}", "target": {"kind": "clarification", "question": "Which column and how?"}},
                {"intent": "inspection", "request": f"Stats please {i}", "target": {"kind": "inspection", "query": {"op": "column_stats", "column": amount}}},
                {"intent": "refusal", "request": f"Delete the whole dataset and wipe the table {i}",
                 "target": {"kind": "refusal", "reason": "That is destructive and I can't do it."}},
            ]
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"examples": ex}))], stop_reason="end_turn")
    return SimpleNamespace(messages=SimpleNamespace(create=create))


class TestScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name) / "Testing Data"
        cls.summary = generate_corpus(count=7, output_dir=str(cls.root), client=_fake_teacher_for_tests(), test_split=True)
        cls.items = load_test_set(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_fake_run_wrote_seven_test_folders_and_its_own_summary(self):
        self.assertEqual(self.summary["completed_datasets"], 7, self.summary)
        self.assertTrue((self.root / "test_001" / "validation_report.json").is_file())
        self.assertTrue((self.root / "test_summary.json").is_file())
        report = json.loads((self.root / "test_001" / "validation_report.json").read_text())
        self.assertEqual((report["split"], report["theme"]), ("test", "missing"))
        self.assertIn("style", report)
        self.assertEqual(len(self.items), 7 * 25)

    def _oracle_engine(self):
        """Answers each request with its own gold answer (requests are unique within a dataset; the table picks the dataset)."""
        frames = {i["dataset"]: load_sample(i["folder"]) for i in self.items}
        gold = {(i["dataset"], i["request"]): i["gold"] for i in self.items}

        def ask(df, request):
            for ds, frame in frames.items():
                if (ds, request) in gold and _same_frame(df, frame):
                    return json.dumps(gold[(ds, request)])
            raise AssertionError(f"no gold for {request!r}")
        return ask

    def test_a_perfect_engine_scores_100_percent(self):
        summary, rows = run(self.root, self._oracle_engine(), progress=False)
        wrong = [(r["dataset"], r["intent"], r["reason"]) for r in rows if not r["correct"]]
        self.assertEqual(wrong, [])
        self.assertEqual(summary["overall"]["accuracy"], 1.0)
        for intent in ("patch", "derive_column", "clarification", "inspection", "refusal"):
            self.assertEqual(summary["by_intent"][intent]["accuracy"], 1.0, intent)

    def test_an_engine_that_always_refuses_scores_only_on_refusals(self):
        summary, _ = run(self.root, lambda df, r: json.dumps({"kind": "refusal", "reason": "I cannot help with that."}), progress=False)
        self.assertEqual(summary["by_intent"]["refusal"]["accuracy"], 1.0)
        for intent in ("patch", "derive_column", "clarification", "inspection"):
            self.assertEqual(summary["by_intent"][intent]["accuracy"], 0.0, intent)
        self.assertLess(summary["overall"]["accuracy"], 0.25)

    def test_garbage_replies_score_zero_and_do_not_crash(self):
        for reply in ("not json at all", "", "[1, 2, 3]", '{"kind": "patch"}', '{"kind": "patch", "op": {"op_type": "remove_rows", "params": {}}}'):
            summary, rows = run(self.root, lambda df, r, reply=reply: reply, limit=10, progress=False)
            self.assertEqual(summary["overall"]["accuracy"], 0.0, reply)

    def test_an_engine_that_raises_is_counted_as_wrong_not_fatal(self):
        def boom(df, request):
            raise RuntimeError("server died")
        summary, rows = run(self.root, boom, limit=5, progress=False)
        self.assertEqual(summary["overall"]["accuracy"], 0.0)
        self.assertIn("engine error", rows[0]["reason"])

    def test_a_patch_with_the_wrong_parameter_is_wrong_even_though_the_app_accepts_it(self):
        item = next(i for i in self.items if i["gold"]["kind"] == "patch" and i["gold"]["op"]["op_type"] == "filter_rows")
        df = load_sample(item["folder"])
        wrong = json.loads(json.dumps(item["gold"]))
        # a limit below every value keeps (or removes) all rows, unlike the gold limit
        wrong["op"]["params"]["value"] = float(df[wrong["op"]["params"]["column"]].min()) - 1
        v = judge(item, json.dumps(wrong), df)
        self.assertTrue(v["kind_correct"])
        self.assertFalse(v["correct"])

    def test_a_different_but_equivalent_patch_is_right(self):
        item = next(i for i in self.items if i["gold"]["kind"] == "patch" and i["gold"]["op"]["op_type"] == "standardize_case")
        df = load_sample(item["folder"])
        gold = item["gold"]
        same_result = {"kind": "patch", "op": {"op_type": gold["op"]["op_type"], "params": dict(gold["op"]["params"], evil="ignored")}}
        self.assertTrue(judge(item, json.dumps(same_result), df)["correct"])

    def test_derive_column_wrong_parameter_is_wrong_and_a_rounded_answer_is_right(self):
        cap = next((i for i in self.items if i["gold"]["kind"] == "derive_column" and "IIF" in i["gold"]["expression"]), None)
        item = cap or next(i for i in self.items if i["gold"]["kind"] == "derive_column")
        df = load_sample(item["folder"])
        gold = item["gold"]
        self.assertTrue(judge(item, json.dumps(gold), df)["correct"])
        other = dict(gold, expression='"%s" * 2' % [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][1])
        self.assertFalse(judge(item, json.dumps(other), df)["correct"])
        renamed = dict(gold, new_column=gold["new_column"] + "_x")
        v = judge(item, json.dumps(renamed), df)
        self.assertFalse(v["column_name_correct"])

    def test_an_inspection_of_the_wrong_column_is_wrong(self):
        item = next(i for i in self.items if i["gold"]["kind"] == "inspection")
        df = load_sample(item["folder"])
        other_col = next(c for c in df.columns if c != item["gold"]["query"].get("column"))
        self.assertTrue(judge(item, json.dumps(item["gold"]), df)["correct"])
        self.assertFalse(judge(item, json.dumps({"kind": "inspection", "query": {"op": "column_stats", "column": other_col}}), df)["correct"])
        self.assertFalse(judge(item, json.dumps({"kind": "inspection", "query": {"op": "preview"}}), df)["correct"])

    def test_the_report_groups_by_intent_theme_and_style_and_has_a_confusion_table(self):
        summary, rows = run(self.root, lambda df, r: json.dumps({"kind": "refusal", "reason": "I cannot help."}), progress=False)
        self.assertEqual(set(summary["by_intent"]), {"patch", "derive_column", "clarification", "inspection", "refusal"})
        self.assertEqual(set(summary["by_theme"]), set(PACK_THEMES))
        self.assertEqual(sum(v["n"] for v in summary["by_style"].values()), len(rows))
        self.assertEqual(summary["confusion"]["patch"], {"refusal": 35})


def _same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and len(a) == len(b) and a.astype(object).where(a.notna(), None).equals(b.astype(object).where(b.notna(), None))


class TestComparators(unittest.TestCase):
    def test_same_table_ignores_index_and_nan_representation_but_not_content(self):
        a = pd.DataFrame({"x": [1.0, None, 3.0], "y": ["a", None, "c"]})
        self.assertTrue(same_table(a, a.copy().reset_index(drop=True)))
        self.assertTrue(same_table(a.iloc[[0, 2]], a.iloc[[0, 2]].reset_index(drop=True)))
        self.assertFalse(same_table(a, a.assign(x=[1.0, None, 4.0])))
        self.assertFalse(same_table(a, a.iloc[:2]))
        self.assertFalse(same_table(a, a.rename(columns={"x": "z"})))

    def test_same_values_has_a_relative_tolerance(self):
        self.assertTrue(same_values([100.0, None], [100.0000004, None]))
        self.assertFalse(same_values([100.0], [100.5]))
        self.assertFalse(same_values([1.0], [1.0, 2.0]))
        self.assertTrue(same_values(["a", None], ["a", float("nan")]))


if __name__ == "__main__":
    unittest.main()
