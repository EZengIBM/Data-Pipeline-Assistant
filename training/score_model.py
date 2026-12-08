"""Score the fine-tuned ETL model on the held-out test set.

Usage:
    python training/score_model.py                          # model in models/, test set in "Testing Data"
    python training/score_model.py --engine base            # the same GGUF WITHOUT the LoRA: the before-training baseline
    python training/score_model.py --engine rules           # score the rule fallback instead, for comparison
    python training/score_model.py --engine app             # model first, rules on failure (what users get)
    python training/score_model.py --limit 5 --out "Testing Data/score_quick.json"

Every request is sent with the same prompt the app builds (llm.action_adapter.build_action_messages). The reply goes
through the app's own validator (parse_action), and each answer is judged by its RESULT on the saved sample table, not by
string equality with the gold answer, because the same change can be written several ways.

  patch          correct when the model's op, run on the sample, gives the same table as the gold op
  derive_column  correct when the model's formula gives the gold column values (same tolerance as the generator)
  clarification  correct when the model asks a question
  inspection     correct when the model asks for the same inspection (op, and column when one is named)
  refusal        correct when the model refuses

Writes a JSON report with every answer, and prints accuracy by intent, by theme and by writing style.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ops import apply_op  # noqa: E402
from core.schema import TransformOp  # noqa: E402
from llm.action_adapter import build_action_messages, parse_action  # noqa: E402
from llm.validation import extract_json_from_llm_response  # noqa: E402

INTENTS = ("patch", "derive_column", "clarification", "inspection", "refusal")
REL_TOL = 5e-6  # same relative tolerance the corpus generator uses for derived values


def load_sample(folder: Path) -> pd.DataFrame:
    """The sample table exactly as it was generated: only empty cells are missing, so 'N/A' stays text."""
    return pd.read_csv(folder / "sample.csv", keep_default_na=False, na_values=[""])


def load_test_set(root: Path) -> list[dict[str, Any]]:
    """All complete test folders under ``root``, one entry per verified example."""
    items: list[dict[str, Any]] = []
    for folder in sorted(root.glob("test_*")):
        try:
            report = json.loads((folder / "validation_report.json").read_text(encoding="utf-8"))
            if report.get("status") != "complete":
                continue
            requests = json.loads((folder / "requests.json").read_text(encoding="utf-8"))
            targets = json.loads((folder / "verified_gold_targets.json").read_text(encoding="utf-8"))
            schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for k, (req, gold) in enumerate(zip(requests, targets)):
            items.append({"dataset": folder.name, "folder": folder, "index": k, "request": req["request"],
                          "intent": req["intent"], "gold": gold["target"], "theme": report.get("theme", schema.get("theme", "?")),
                          "style": report.get("style", schema.get("style", "?")), "dataset_id": schema.get("dataset_id", folder.name)})
    return items


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    """Compare tables by content: missing values as None, numbers rounded, index reset."""
    out = df.reset_index(drop=True).copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(9)
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out


def same_table(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and len(a) == len(b) and _norm(a).equals(_norm(b))


def same_values(got: list, want: list) -> bool:
    if len(got) != len(want):
        return False
    for g, w in zip(got, want):
        if (g is None or (isinstance(g, float) and pd.isna(g))) and (w is None or (isinstance(w, float) and pd.isna(w))):
            continue
        try:
            if abs(float(g) - float(w)) > REL_TOL * max(1.0, abs(float(w))):
                return False
        except (TypeError, ValueError):
            if str(g) != str(w):
                return False
    return True


def gold_result(gold: dict[str, Any], df: pd.DataFrame) -> Any:
    """What the gold answer does to the sample: a table for patch, a column of values for derive_column."""
    if gold["kind"] == "patch":
        out, _ = apply_op(df.copy(), TransformOp(op_type=gold["op"]["op_type"], params=gold["op"].get("params", {})))
        return out
    if gold["kind"] == "derive_column":
        res = parse_action(gold, df, "gold")
        out, _ = apply_op(df.copy(), res.cards[0].op)
        return out[res.cards[0].op.params["new_column"]].tolist()
    return None


def judge(item: dict[str, Any], raw: str, df: pd.DataFrame) -> dict[str, Any]:
    """Score one reply. Never raises."""
    gold = item["gold"]
    want = gold["kind"]
    parsed = extract_json_from_llm_response(raw or "")
    said = parsed.get("kind") if isinstance(parsed, dict) else None
    out: dict[str, Any] = {"expected_kind": want, "predicted_kind": said, "valid_json": isinstance(parsed, dict),
                           "kind_correct": said == want, "correct": False, "reason": ""}
    if not isinstance(parsed, dict):
        out["reason"] = "reply is not a JSON object"
        return out
    result = parse_action(parsed, df, item["request"])
    out["app_accepts"] = result.kind != "invalid"
    if said != want:
        out["reason"] = f"answered {said!r}, expected {want!r}"
        return out
    if result.kind == "invalid":
        out["reason"] = f"rejected by the app: {result.message}"
        return out
    try:
        if want == "patch":
            got, _ = apply_op(df.copy(), result.cards[0].op)
            out["correct"] = same_table(got, gold_result(gold, df))
            out["reason"] = "" if out["correct"] else "the change differs from the gold change on the sample"
        elif want == "derive_column":
            op = result.cards[0].op
            got, _ = apply_op(df.copy(), op)
            out["column_name_correct"] = op.params["new_column"] == gold["new_column"]
            out["correct"] = same_values(got[op.params["new_column"]].tolist(), gold_result(gold, df))
            out["reason"] = "" if out["correct"] else "the derived values differ from the gold values"
        elif want == "inspection":
            g, p = gold.get("query", {}), result.inspection or {}
            out["correct"] = p.get("op") == g.get("op") and (g.get("column") is None or p.get("column") == g.get("column"))
            out["reason"] = "" if out["correct"] else f"inspected {p}, expected {g}"
        else:  # clarification / refusal: choosing the right kind with a usable message is the task
            out["correct"] = True
    except Exception as exc:  # the model's answer must not crash the scorer
        out["reason"] = f"could not run the answer ({type(exc).__name__}: {str(exc)[:120]})"
    return out


# --- engines -----------------------------------------------------------------------------------------------------------
def model_engine(models_dir: str, use_lora: bool = True) -> Callable[[pd.DataFrame, str], str]:
    """The app's model, called exactly as LLMClient.generate_action calls it (use_lora=False: plain base model)."""
    from llm.client import LLMClient
    client = LLMClient(models_dir=models_dir, use_lora=use_lora)
    if client.model is None:
        raise SystemExit(f"No model loaded: {client.backend_status}")
    print(f"[model] {client.backend_status}", flush=True)

    def ask(df: pd.DataFrame, request: str) -> str:
        with client._infer_lock:
            reply = client.model.create_chat_completion(messages=build_action_messages(df, request), temperature=0.0,
                                                        max_tokens=400, response_format={"type": "json_object"})
        return reply["choices"][0]["message"]["content"]
    return ask


def rules_engine() -> Callable[[pd.DataFrame, str], str]:
    """The rule fallback, wrapped in the model's reply format so it is scored the same way."""
    from core.profiler import profile_dataset
    from llm.fallback_engine import FallbackEngine

    def ask(df: pd.DataFrame, request: str) -> str:
        cards = FallbackEngine.synthesize_custom_proposals(profile_dataset(df), request)
        if not cards:
            # The rules have no way to ask a question; "no step" is reported as its own kind so it is never
            # counted as a correct clarification (the app shows an "I couldn't turn this into a step" notice)
            return json.dumps({"kind": "no_step", "message": "The rules could not map this request to a step."})
        op = cards[0].op
        if op.op_type.value == "engineer_feature" and op.params.get("expression_type") == "formula":
            return json.dumps({"kind": "derive_column", "new_column": op.params["new_column"], "expression": op.params["expression"]})
        return json.dumps({"kind": "patch", "op": {"op_type": op.op_type.value, "params": op.params}}, default=str)
    return ask


def app_engine(models_dir: str) -> Callable[[pd.DataFrame, str], str]:
    """Model first; if the app would reject its answer, the rule fallback (what the custom-request box does)."""
    model, rules = model_engine(models_dir), rules_engine()

    def ask(df: pd.DataFrame, request: str) -> str:
        raw = model(df, request)
        parsed = extract_json_from_llm_response(raw or "")
        if isinstance(parsed, dict) and parse_action(parsed, df, request).kind != "invalid":
            return raw
        # Like resolve_custom_request: an invalid model answer falls back to the rules
        return rules(df, request)
    return ask


# --- report ------------------------------------------------------------------------------------------------------------
def _rate(rows: list[dict[str, Any]], key: str = "correct") -> dict[str, Any]:
    n = len(rows)
    return {"n": n, "accuracy": round(sum(bool(r[key]) for r in rows) / n, 4) if n else None}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = lambda field: {k: _rate(v) for k, v in sorted(_group(rows, field).items())}  # noqa: E731
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        confusion[r["expected_kind"]][str(r["predicted_kind"])] += 1
    return {
        "overall": _rate(rows),
        "kind_accuracy": _rate(rows, "kind_correct"),
        "valid_json_rate": _rate(rows, "valid_json"),
        "app_accepts_rate": _rate([r for r in rows if r["valid_json"]], "app_accepts"),
        "by_intent": by("expected_kind"),
        "by_theme": by("theme"),
        "by_style": by("style"),
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def _group(rows: list[dict[str, Any]], field: str) -> dict[str, list]:
    groups: dict[str, list] = defaultdict(list)
    for r in rows:
        groups[str(r[field])].append(r)
    return groups


def print_summary(s: dict[str, Any], failures: list[dict[str, Any]], show: int) -> None:
    pct = lambda r: "  n/a" if r["accuracy"] is None else f"{100 * r['accuracy']:5.1f}%"  # noqa: E731
    print(f"\nOverall correct   {pct(s['overall'])}  ({s['overall']['n']} requests)")
    print(f"Right action kind {pct(s['kind_accuracy'])}")
    print(f"Valid JSON        {pct(s['valid_json_rate'])}   accepted by the app {pct(s['app_accepts_rate'])}")
    for title, key in (("By intent", "by_intent"), ("By theme", "by_theme"), ("By style", "by_style")):
        print(f"\n{title}:")
        for name, r in s[key].items():
            print(f"  {pct(r)}  n={r['n']:<4} {name[:70]}")
    print("\nConfusion (expected -> answered):")
    for want, row in s["confusion"].items():
        print(f"  {want:14s} " + ", ".join(f"{k}={v}" for k, v in sorted(row.items(), key=lambda kv: -kv[1])))
    if failures and show:
        print(f"\nFirst {min(show, len(failures))} of {len(failures)} failures:")
        for f in failures[:show]:
            print(f"  [{f['dataset']}#{f['index']} {f['expected_kind']}] {f['request'][:90]}")
            print(f"      -> {f['reason']}   reply: {str(f['reply'])[:110]}")


def run(test_dir: Path, ask: Callable[[pd.DataFrame, str], str], limit: Optional[int] = None,
        progress: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    items = load_test_set(test_dir)
    if not items:
        raise SystemExit(f"No complete test folders under {test_dir}")
    if limit:
        items = items[:limit]
    samples: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    start = time.time()
    for k, item in enumerate(items, 1):
        df = samples.setdefault(item["dataset"], load_sample(item["folder"]))
        try:
            raw = ask(df, item["request"])
        except Exception as exc:
            raw = ""
            err = f"engine error: {type(exc).__name__}: {str(exc)[:120]}"
        else:
            err = None
        verdict = judge(item, raw, df)
        if err:
            verdict["reason"] = err
        rows.append({**{k2: item[k2] for k2 in ("dataset", "index", "request", "intent", "theme", "style")},
                     "gold": item["gold"], "reply": raw, **verdict})
        if progress and (k % 25 == 0 or k == len(items)):
            print(f"  {k}/{len(items)} scored, {time.time() - start:.0f}s", flush=True)
    return summarise(rows), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-dir", default="Testing Data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--engine", choices=("model", "base", "rules", "app"), default="model",
                        help="model = fine-tuned (base + LoRA); base = the same GGUF without the LoRA; "
                             "rules = rule fallback; app = model then rules")
    parser.add_argument("--limit", type=int, help="Score only the first N requests")
    parser.add_argument("--out", help="Report path (default: <test-dir>/score_<engine>.json)")
    parser.add_argument("--show-failures", type=int, default=15)
    args = parser.parse_args()

    ask = {"model": lambda: model_engine(args.models_dir), "base": lambda: model_engine(args.models_dir, use_lora=False),
           "rules": rules_engine,
           "app": lambda: app_engine(args.models_dir)}[args.engine]()
    summary, rows = run(Path(args.test_dir), ask, args.limit)
    failures = [r for r in rows if not r["correct"]]
    print_summary(summary, failures, args.show_failures)
    out = Path(args.out) if args.out else Path(args.test_dir) / f"score_{args.engine}.json"
    out.write_text(json.dumps({"engine": args.engine, "test_dir": str(args.test_dir), "summary": summary, "results": rows},
                              ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
