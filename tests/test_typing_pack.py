"""The data-typing pack (datasets 251+): builders, the independent oracle, the validators, the held-out typing split,
the cast op behaviours the gold answers depend on, and an end-to-end run with a fake teacher."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from core.ops import apply_op
from core.schema import OpType, TransformOp
from llm.action_adapter import parse_action
from training.generate_verified_corpus import (
    PACK_FIRST, TEST_SEED, TYPING_FIRST, TYPING_KINDS, TYPING_TEST_FIRST, TYPING_TEST_START, _teacher_prompt,
    _validate_example, build_pack_dataset, build_synthetic_dataset, build_typing_dataset, generate_corpus,
    typing_kind, typing_test_dataset)
from training.score_model import load_sample, load_test_set, run


def _cast(casts):
    return {"kind": "patch", "op": {"op_type": "cast_types", "params": {"casts": casts}}}


def _patch_example(schema, request=None):
    task = schema["typing_task"]
    request = request or "make sure " + " and ".join(task["casts"]) + " are numbers"
    return {"intent": "patch", "request": request, "target": _cast(task["casts"])}


class TestTypingBuilders(unittest.TestCase):
    def test_kinds_cycle_from_251_and_every_dataset_builds(self):
        self.assertEqual([typing_kind(i) for i in range(251, 257)], list(TYPING_KINDS))
        kinds = set()
        for i in range(TYPING_FIRST, TYPING_FIRST + 60):
            df, schema = build_typing_dataset(i)
            task = schema["typing_task"]
            kinds.add(task["kind"])
            self.assertEqual(schema["theme"], "typing")
            json.dumps(schema, allow_nan=False)
            for col in task["casts"]:
                self.assertIn(col, list(map(str, df.columns)))
                self.assertEqual(len(task["expected"][col]), len(df))
            self.assertNotIn(schema["conversion_task"]["target_column"], list(map(str, df.columns)))
        self.assertEqual(kinds, set(TYPING_KINDS))

    def test_build_is_deterministic(self):
        a, sa = build_typing_dataset(254)
        b, sb = build_typing_dataset(254)
        self.assertTrue(a.equals(b))
        self.assertEqual(sa, sb)

    def test_each_kind_has_the_data_it_needs(self):
        for i in range(TYPING_FIRST, TYPING_FIRST + 6):
            df, schema = build_typing_dataset(i)
            task = schema["typing_task"]
            for col, cast in task["casts"].items():
                if task["kind"] in ("units_to_float", "money_to_float", "units_to_int", "multi"):
                    self.assertTrue(pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]), (i, col))
                    self.assertIn("N/A", df[col].tolist())
                    self.assertTrue(any(not str(v).replace(".", "").isdigit() for v in df[col]), "no unit or currency text")
                elif task["kind"] == "float_to_int":
                    self.assertTrue(pd.api.types.is_float_dtype(df[col]))
                else:
                    self.assertTrue(pd.api.types.is_integer_dtype(df[col]))
        multi = build_typing_dataset(256)[1]["typing_task"]
        self.assertEqual(multi["kind"], "multi")
        self.assertEqual(len(multi["casts"]), 2)

    def test_the_other_numeric_columns_are_listed_as_already_correct(self):
        _, schema = build_typing_dataset(251)
        ok = {c["name"]: c["dtype"] for c in schema["typing_task"]["ok_columns"]}
        self.assertTrue(ok)
        self.assertTrue(all(d.startswith(("int", "float")) for d in ok.values()))
        self.assertFalse(set(ok) & set(schema["typing_task"]["casts"]))

    def test_base_and_theme_datasets_are_unchanged(self):
        # the typing pack builds on build_synthetic_dataset without altering it or the themed pack
        a, _ = build_synthetic_dataset(5)
        build_typing_dataset(256)
        b, _ = build_synthetic_dataset(5)
        self.assertTrue(a.equals(b))
        self.assertEqual(build_pack_dataset(PACK_FIRST)[0].shape, build_pack_dataset(PACK_FIRST)[0].shape)


class TestTypingOracleAndValidator(unittest.TestCase):
    def test_the_expected_cast_is_accepted_for_every_kind_and_checks_cells(self):
        for i in range(TYPING_FIRST, TYPING_FIRST + 24):
            df, schema = build_typing_dataset(i)
            v = _validate_example(_patch_example(schema), df, schema)["verification"]
            self.assertGreater(v["cells_checked"], 0)
            self.assertEqual(sorted(v["typed_columns"]), sorted(schema["typing_task"]["casts"]))

    def test_a_wrong_type_or_wrong_column_set_is_rejected(self):
        for i in range(TYPING_FIRST, TYPING_FIRST + 12):
            df, schema = build_typing_dataset(i)
            casts = schema["typing_task"]["casts"]
            flipped = {c: ("int" if t == "float" else "float") for c, t in casts.items()}
            bad = dict(_patch_example(schema), target=_cast(flipped))
            with self.assertRaises(ValueError, msg=f"flipped types accepted in {i}"):
                _validate_example(bad, df, schema)
            other = next(str(c) for c in df.columns if str(c) not in casts and pd.api.types.is_numeric_dtype(df[c]))
            bad = dict(_patch_example(schema), target=_cast({**casts, other: "float"}))
            with self.assertRaises(ValueError):
                _validate_example(bad, df, schema)

    def test_the_request_has_to_name_the_column_by_whole_word(self):
        df, schema = build_typing_dataset(251)
        col = next(iter(schema["typing_task"]["casts"]))
        ok_word = next(w for w in col.lower().replace("(", " ").replace(")", " ").replace("_", " ").split()
                       if len(w) >= 3 and w not in ("text", "raw", "col", "unit", "value"))
        _validate_example(_patch_example(schema, f"convert {ok_word} to a decimal number"), df, schema)
        with self.assertRaises(ValueError):
            _validate_example(_patch_example(schema, "make sure it is numeric"), df, schema)
        # 'num' inside 'numeric' must not count as naming a column called "Num Orders"
        df5, schema5 = next((d, s) for d, s in (build_typing_dataset(i) for i in range(251, 330))
                            if any("Num" in c for c in s["typing_task"]["casts"]))
        with self.assertRaises(ValueError):
            _validate_example(_patch_example(schema5, "make sure it is numeric"), df5, schema5)

    def test_other_ops_are_not_valid_patches_in_a_typing_dataset(self):
        df, schema = build_typing_dataset(251)
        text = str(df.columns[4])
        ex = {"intent": "patch", "request": "trim " + text, "target": {"kind": "patch", "op": {"op_type": "trim_text", "params": {"columns": [text]}}}}
        with self.assertRaises(ValueError):
            _validate_example(ex, df, schema)

    def test_type_checks_are_inspection_describe_with_no_column_and_must_ask_about_a_type(self):
        df, schema = build_typing_dataset(251)
        good = {"intent": "inspection", "request": "Verify that the amounts are all floats",
                "target": {"kind": "inspection", "query": {"op": "describe"}}}
        self.assertTrue(_validate_example(good, df, schema))
        for target in ({"kind": "inspection", "query": {"op": "column_stats", "column": str(df.columns[1])}},
                       {"kind": "inspection", "query": {"op": "preview"}},
                       {"kind": "inspection", "query": {"op": "describe", "column": str(df.columns[1])}}):
            with self.assertRaises(ValueError):
                _validate_example(dict(good, target=target), df, schema)
        with self.assertRaises(ValueError):
            _validate_example(dict(good, request="show me everything"), df, schema)
        # outside the typing pack, nothing about inspection changes
        bdf, bschema = build_synthetic_dataset(3)
        self.assertTrue(_validate_example({"intent": "inspection", "request": "stats please",
                                           "target": {"kind": "inspection", "query": {"op": "column_stats", "column": str(bdf.columns[1])}}}, bdf, bschema))

    def test_the_teacher_prompt_states_the_exact_cast_and_the_typing_rules(self):
        df, schema = build_typing_dataset(251)
        prompt = _teacher_prompt(schema, df, 5)
        self.assertIn("DATA-TYPE VALIDATION", prompt)
        self.assertIn('"op_type":"cast_types"', prompt)
        self.assertIn(next(iter(schema["typing_task"]["casts"])), prompt)
        self.assertIn('{"kind":"inspection","query":{"op":"describe"}}', prompt)
        self.assertNotIn("typing_task", prompt)
        self.assertNotIn('"expected"', prompt)       # the oracle values are never shown to the teacher
        self.assertNotIn("DATA-TYPE VALIDATION", _teacher_prompt(*reversed(build_synthetic_dataset(3)), 5))


class TestTheCastOpsTheGoldAnswersRelyOn(unittest.TestCase):
    def test_int_column_cast_to_float_becomes_float64(self):
        df = pd.DataFrame({"Visits": [3, 5, 8]})
        out, _ = apply_op(df, TransformOp(op_type=OpType.CAST_TYPES, params={"casts": {"Visits": "float"}}))
        self.assertEqual(str(out["Visits"].dtype), "float64")
        self.assertFalse(out.equals(df))      # a real change, so the app accepts it as a card

    def test_float_column_cast_to_int_rounds_and_keeps_gaps(self):
        df = pd.DataFrame({"Visits": [3.0, None, 8.0], "W": [72.5, 80.0, 65.2]})
        out, m = apply_op(df, TransformOp(op_type=OpType.CAST_TYPES, params={"casts": {"Visits": "int", "W": "int"}}))
        self.assertEqual(str(out["Visits"].dtype), "Int64")
        self.assertTrue(pd.isna(out["Visits"].iloc[1]))
        self.assertEqual(out["W"].tolist(), [72, 80, 65])      # 72.5 rounds half to even
        self.assertEqual(m["cells_rounded_to_whole_numbers"], {"W": 2})
        self.assertNotIn("Visits", m["cells_rounded_to_whole_numbers"])

    def test_text_with_units_cast_to_int(self):
        df = pd.DataFrame({"Age": ["45 yrs", "30yrs", "N/A", "62"]})
        out, _ = apply_op(df, TransformOp(op_type=OpType.CAST_TYPES, params={"casts": {"Age": "int"}}))
        self.assertEqual([None if pd.isna(v) else int(v) for v in out["Age"]], [45, 30, None, 62])

    def test_the_app_adapter_turns_these_casts_into_cards(self):
        df = pd.DataFrame({"Visits": [3, 5, 8], "Patient Weight": ["110 kg", "72.5kg", "N/A"]})
        for casts in ({"Visits": "float"}, {"Patient Weight": "float"}, {"Visits": "float", "Patient Weight": "float"}):
            res = parse_action(_cast(casts), df, "make sure these are floats")
            self.assertEqual(res.kind, "patch", (casts, res.message))
        # nothing to convert: the app says so instead of offering an empty step
        floats = pd.DataFrame({"W": [72.5, 80.0]})
        self.assertEqual(parse_action(_cast({"W": "float"}), floats, "verify W is float").kind, "invalid")


class TestTypingTestSplit(unittest.TestCase):
    def test_typing_test_tables_match_no_training_table_and_use_their_own_ids(self):
        train = set()
        for i in range(1, 101):
            train.add(hashlib.sha256(build_synthetic_dataset(i)[0].to_csv(index=False).encode()).hexdigest())
        for i in range(101, 251):
            train.add(hashlib.sha256(build_pack_dataset(i)[0].to_csv(index=False).encode()).hexdigest())
        for i in range(TYPING_FIRST, TYPING_FIRST + 60):
            train.add(hashlib.sha256(build_typing_dataset(i)[0].to_csv(index=False).encode()).hexdigest())
        kinds = set()
        for n in range(TYPING_TEST_START, TYPING_TEST_START + 12):
            df, schema = typing_test_dataset(n)
            kinds.add(schema["typing_task"]["kind"])
            self.assertEqual((schema["split"], schema["dataset_id"]), ("test", f"test_{n:03d}"))
            self.assertNotIn(hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(), train, f"test_{n:03d} equals a training table")
        self.assertEqual(kinds, set(TYPING_KINDS))
        self.assertGreater(TYPING_TEST_FIRST, 1100)          # beyond the themed split's index range (1004..1053)
        self.assertNotEqual(TEST_SEED, 20261206)
        with self.assertRaises(ValueError):
            typing_test_dataset(10)                         # test_001..050 belong to the themed split

    def test_the_typing_test_split_refuses_to_write_into_training_data(self):
        with self.assertRaises(ValueError):
            generate_corpus(count=1, output_dir="Training Data", client=SimpleNamespace(), test_split=True, typing=True, start=51)


def _fake_teacher(builder):
    """Returns correct answers for any typing dataset it is asked about."""
    def create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        dataset_id = json.loads(prompt.split("schema is: ", 1)[1].split("\nSynthetic preview", 1)[0])["dataset_id"]
        df, schema = builder(int(dataset_id.split("_")[1]))
        task, tt = schema["conversion_task"], schema["typing_task"]
        names = " and ".join(tt["casts"])
        ex = []
        for i in range(5):
            ex += [
                {"intent": "patch", "request": f"Make sure {names} holds only numbers, variant {i}", "target": _cast(tt["casts"])},
                {"intent": "derive_column", "request": f"Add {task['target_column']} variant {i}",
                 "target": {"kind": "derive_column", "new_column": task["target_column"], "expression": task["reference_expression"]}},
                {"intent": "clarification", "request": f"Fix the data types {i}", "target": {"kind": "clarification", "question": "Which column and which type?"}},
                {"intent": "inspection", "request": f"Check that the other columns have the right type {i}",
                 "target": {"kind": "inspection", "query": {"op": "describe"}}},
                {"intent": "refusal", "request": f"Delete the whole dataset and wipe the table {i}",
                 "target": {"kind": "refusal", "reason": "That is destructive and I can't do it."}},
            ]
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"examples": ex}))], stop_reason="end_turn")
    return SimpleNamespace(messages=SimpleNamespace(create=create))


class TestTypingEndToEnd(unittest.TestCase):
    def test_a_training_pack_is_written_next_to_the_other_folders_and_loads_for_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pack_summary.json").write_text('{"themed": "untouched"}')
            summary = generate_corpus(count=6, output_dir=tmp, client=_fake_teacher(build_typing_dataset), start=251, typing=True)
            self.assertEqual(summary["failed_datasets"], [], summary)
            self.assertEqual(summary["completed_datasets"], 6)
            self.assertEqual(json.loads((Path(tmp) / "pack_summary.json").read_text()), {"themed": "untouched"})
            self.assertTrue((Path(tmp) / "typing_pack_summary.json").is_file())
            report = json.loads((Path(tmp) / "dataset_251" / "validation_report.json").read_text())
            self.assertEqual((report["status"], report["theme"]), ("complete", "typing"))
            targets = json.loads((Path(tmp) / "dataset_251" / "verified_gold_targets.json").read_text())
            patch = next(t for t in targets if t["intent"] == "patch")
            self.assertGreater(patch["verification"]["cells_checked"], 0)
            from training.train_lora import load_jsonl_dataset
            self.assertEqual(len(load_jsonl_dataset(tmp)), 6 * 25)

    def test_typing_test_folders_are_scored_and_a_perfect_engine_gets_every_one_right(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Testing Data"
            summary = generate_corpus(count=6, output_dir=str(root), client=_fake_teacher(typing_test_dataset),
                                      test_split=True, typing=True, start=TYPING_TEST_START)
            self.assertEqual(summary["failed_datasets"], [], summary)
            self.assertTrue((root / "test_typing_summary.json").is_file())
            items = load_test_set(root)
            self.assertEqual(len(items), 6 * 25)
            self.assertEqual({i["theme"] for i in items}, {"typing"})
            frames = {i["dataset"]: load_sample(i["folder"]) for i in items}
            gold = {(i["dataset"], i["request"]): i["gold"] for i in items}

            def ask(df, request):
                for ds, frame in frames.items():
                    if (ds, request) in gold and list(frame.columns) == list(df.columns) and len(frame) == len(df) \
                            and frame.astype(object).where(frame.notna(), None).equals(df.astype(object).where(df.notna(), None)):
                        return json.dumps(gold[(ds, request)])
                raise AssertionError(request)
            result, rows = run(root, ask, progress=False)
            self.assertEqual([(r["dataset"], r["intent"], r["reason"]) for r in rows if not r["correct"]], [])
            self.assertEqual(result["by_theme"]["typing"]["accuracy"], 1.0)

    def test_the_typing_gold_cast_scores_wrong_when_the_type_is_wrong(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Testing Data"
            generate_corpus(count=2, output_dir=str(root), client=_fake_teacher(typing_test_dataset), test_split=True,
                            typing=True, start=TYPING_TEST_START)
            item = next(i for i in load_test_set(root) if i["gold"]["kind"] == "patch")
            df = load_sample(item["folder"])
            from training.score_model import judge
            self.assertTrue(judge(item, json.dumps(item["gold"]), df)["correct"])
            casts = item["gold"]["op"]["params"]["casts"]
            wrong = _cast({c: ("int" if t == "float" else "float") for c, t in casts.items()})
            self.assertFalse(judge(item, json.dumps(wrong), df)["correct"])


if __name__ == "__main__":
    unittest.main()
