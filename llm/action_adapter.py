"""Adapter between the fine-tuned ETL model and the app.

The LoRA is trained to answer one request with one typed JSON action (``patch``, ``derive_column``,
``inspection``, ``clarification`` or ``refusal``). The UI works with ``ProposalCard`` objects, so this
module (1) builds the prompt in exactly the training format, (2) validates the reply against the real
DataFrame, and (3) converts each action kind into cards or a message the UI can show.

Nothing the model returns is trusted: ops and params are allowlisted, column names must exist, formulas go
through ``core.formula`` and every card is dry-run on the data before it is offered.
"""
from __future__ import annotations

import html
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from core.formula import evaluate_formula, quote_known_columns, validate_formula
from core.ops import apply_op
from core.units import verify_conversion
from core.schema import OpType, ProposalCard, TransformOp
from llm.validation import extract_json_from_llm_response

# Must stay identical to training.train_lora.ACTION_SYSTEM_PROMPT (tests/test_action_adapter.py checks this).
ACTION_SYSTEM_PROMPT = ("You are a safe ETL assistant. Reply with one valid JSON object whose \"kind\" is one of "
                        "patch, derive_column, inspection, clarification or refusal. Never invent columns.")

# Same ops and parameter names the corpus validator accepted for ``patch`` targets.
PATCH_PARAMS: Dict[str, set] = {
    "trim_text": {"columns", "collapse_internal"},
    "standardize_nulls": {"columns", "sentinels"},
    "deduplicate": {"columns", "keep"},
    "cast_types": {"casts"},
    "rename_column": {"mapping"},
    "filter_rows": {"column", "operator", "value"},
    "standardize_case": {"columns", "case"},
    "replace_values": {"column", "old_value", "new_value"},
    "drop_nulls": {"columns", "how"},
    "fill_nulls": {"columns", "strategy", "value"},
    "parse_dates": {"columns", "format", "output_format"},
}
FILL_STRATEGIES = {"value", "mean", "median", "mode", "ffill", "bfill"}
DROP_HOW = {"any", "all"}
FILTER_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "in", "not in", "contains", "is_null", "is_not_null"}
INSPECTION_OPS = {"describe", "preview", "column_stats"}


@dataclass
class ActionResult:
    """What the model decided. ``cards`` is non-empty only for patch / derive_column."""
    kind: str  # patch | derive_column | inspection | clarification | refusal | invalid
    cards: List[ProposalCard] = field(default_factory=list)
    message: str = ""
    inspection: Optional[Dict[str, Any]] = None


def build_action_messages(df: pd.DataFrame, request: str, dataset_id: str = "user_dataset") -> List[Dict[str, str]]:
    """Chat messages in the same shape as the training records (no intent field: the model chooses it)."""
    columns = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        # Missing cells are written as null, exactly as in the training schemas (json.dumps would write bare NaN)
        samples = [None if (not isinstance(v, (list, dict)) and pd.isna(v)) else v for v in df[col].head(4).tolist()]
        columns.append({"name": str(col), "dtype": "str" if dtype == "object" else dtype, "sample_values": samples})
    payload = {"dataset_id": dataset_id, "schema": columns, "request": request}
    return [{"role": "system", "content": ACTION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)}]


def _invalid(message: str) -> ActionResult:
    return ActionResult(kind="invalid", message=message)


def _referenced_columns(op_type: str, params: Dict[str, Any]) -> List[str]:
    refs: List[str] = []
    if isinstance(params.get("columns"), list):
        refs.extend(params["columns"])
    if isinstance(params.get("column"), str):
        refs.append(params["column"])
    if op_type == "cast_types" and isinstance(params.get("casts"), dict):
        refs.extend(params["casts"].keys())
    if op_type == "rename_column" and isinstance(params.get("mapping"), dict):
        refs.extend(params["mapping"].keys())
    return refs


def _column_resolver(df: pd.DataFrame):
    """Map a column name the model wrote to the real one: exact, else ignoring surrounding spaces and case.

    Real headers often carry stray whitespace (' Patient Full Name'), which the model naturally drops."""
    exact = set(df.columns)
    loose: Dict[str, List[Any]] = {}
    for col in df.columns:
        loose.setdefault(str(col).strip().casefold(), []).append(col)

    def resolve(name: Any) -> Any:
        if name in exact or not isinstance(name, str):
            return name
        matches = loose.get(name.strip().casefold(), [])
        return matches[0] if len(matches) == 1 else name
    return resolve


def _resolve_params(params: Dict[str, Any], resolve) -> Dict[str, Any]:
    out = dict(params)
    if isinstance(out.get("columns"), list):
        out["columns"] = [resolve(c) for c in out["columns"]]
    if isinstance(out.get("column"), str):
        out["column"] = resolve(out["column"])
    for key in ("casts", "mapping"):
        if isinstance(out.get(key), dict):
            out[key] = {resolve(k): v for k, v in out[key].items()}
    return out


def _patch_card(action: Dict[str, Any], df: pd.DataFrame, request: str) -> ActionResult:
    op = action.get("op")
    if not isinstance(op, dict):
        return _invalid("The model's reply had no operation.")
    op_type = str(op.get("op_type", "")).strip().lower()
    params = op.get("params", {})
    if op_type not in PATCH_PARAMS or not isinstance(params, dict):
        return _invalid(f"Unsupported operation: {op_type or 'none'}.")
    params = _resolve_params({k: v for k, v in params.items() if k in PATCH_PARAMS[op_type]}, _column_resolver(df))
    missing = [c for c in _referenced_columns(op_type, params) if c not in df.columns]
    if missing:
        return _invalid("The model referred to columns that don't exist: " + ", ".join(map(str, missing)))
    # Closed value sets: an unknown strategy or operator would otherwise be ignored by the op, which silently does nothing
    if op_type == "drop_nulls":
        # Name the columns: with none, the op checks every column and would delete most rows of a messy table
        if not params.get("columns"):
            return _invalid("Say which column(s) to check for missing values.")
        if params.get("how", "any") not in DROP_HOW:
            return _invalid(f"Unsupported value for how: {params.get('how')}.")
    if op_type == "fill_nulls":
        if not params.get("columns"):
            return _invalid("Say which column(s) to fill.")
        strategy = params.get("strategy", "value")
        if strategy not in FILL_STRATEGIES:
            return _invalid(f"Unsupported fill strategy: {strategy}.")
        if strategy == "value" and params.get("value") is None:
            return _invalid("Say which value to fill with.")
    if op_type == "parse_dates":
        if not params.get("columns"):
            return _invalid("Say which date column(s) to parse.")
        # Without a format, values in another format silently become empty; require the one the dates use
        fmt = params.get("format")
        if not isinstance(fmt, str) or "%" not in fmt:
            return _invalid("Say which format the dates are written in.")
        for c in params["columns"]:
            parsed = pd.to_datetime(df[c], format=fmt, errors="coerce")
            if int(parsed.isna().sum()) > int(df[c].isna().sum()):
                return _invalid(f"Some dates in {c} are not in the format {fmt}.")
    if op_type == "filter_rows" and params.get("operator", "==") not in FILTER_OPERATORS:
        return _invalid(f"Unsupported filter operator: {params.get('operator')}.")

    transform = TransformOp(op_type=OpType(op_type), params=params)
    try:
        after, _ = apply_op(df.copy(), transform)
    except Exception as exc:
        return _invalid(f"That change could not be applied to your data ({type(exc).__name__}).")
    if after.equals(df):
        return _invalid("That change would not alter any data.")
    if after.shape == df.shape and list(after.columns) == list(df.columns):
        changed = int((after.astype(str).values != df.astype(str).values).any(axis=1).sum())
    else:
        changed = abs(len(df) - len(after)) or len(after)
    title = op_type.replace("_", " ").title()
    card = ProposalCard(
        id=f"act_{uuid.uuid4().hex[:8]}",
        title=html.escape(f"{title}: {', '.join(map(str, _referenced_columns(op_type, params))) or 'dataset'}"),
        reason=html.escape(f"Requested: {request.strip()}"),
        measured_impact=f"Changes about {changed} row(s) in the current data.",
        op=transform, category="cleaning", estimated_rows_affected=changed)
    return ActionResult(kind="patch", cards=[card])


def _derive_card(action: Dict[str, Any], df: pd.DataFrame, request: str) -> ActionResult:
    new_col, expression = action.get("new_column"), action.get("expression")
    if not isinstance(new_col, str) or not new_col.strip():
        return _invalid("The model did not name the new column.")
    if new_col in df.columns:
        return _invalid(f"A column named {new_col} already exists; pick a different name.")
    # The corpus only has tidy column names, so models often write names like Systolic BP unquoted
    expression = quote_known_columns(expression, df.columns)
    try:
        sources = validate_formula(expression, df.columns)
        sample = evaluate_formula(df.head(200), expression)
    except Exception as exc:
        return _invalid(f"That formula was rejected: {exc}")
    if sample.isna().all():
        return _invalid("That formula produced no values on your data.")
    # Check unit-conversion constants against the conversion table (the model writes them from memory)
    expression, unit_note = verify_conversion(expression, sources, request, new_col)
    if unit_note:
        sources = validate_formula(expression, df.columns)
    transform = TransformOp(op_type=OpType.ENGINEER_FEATURE, params={
        "new_column": new_col.strip(), "expression_type": "formula",
        "expression": expression.strip(), "source_columns": sources})
    card = ProposalCard(
        id=f"act_{uuid.uuid4().hex[:8]}",
        title=html.escape(f"Create column {new_col.strip()}"),
        reason=html.escape(f"Requested: {request.strip()} (formula: {expression.strip()})"),
        measured_impact=("Adds one new column; existing columns are unchanged."
                         + (f" {unit_note}" if unit_note else "")),
        op=transform, category="feature_engineering", estimated_rows_affected=len(df))
    return ActionResult(kind="derive_column", cards=[card])


def parse_action(raw: Any, df: pd.DataFrame, request: str = "") -> ActionResult:
    """Validate a model reply (text or already-parsed dict) and convert it. Never raises."""
    action = raw if isinstance(raw, dict) else extract_json_from_llm_response(str(raw or ""))
    if not isinstance(action, dict):
        return _invalid("The model did not return a usable answer.")
    kind = action.get("kind")
    try:
        if kind == "patch":
            return _patch_card(action, df, request)
        if kind == "derive_column":
            return _derive_card(action, df, request)
        if kind == "inspection":
            query = action.get("query")
            if (not isinstance(query, dict) or query.get("op") not in INSPECTION_OPS
                    or (query.get("column") is not None and query["column"] not in df.columns)):
                return _invalid("The model asked for an inspection that isn't supported.")
            return ActionResult(kind="inspection", inspection={k: query[k] for k in ("op", "column") if k in query},
                                message="Here is what I found:")
        if kind in ("clarification", "refusal"):
            text = action.get("question" if kind == "clarification" else "reason")
            if not isinstance(text, str) or len(text.strip()) < 8:
                return _invalid("The model's reply was empty.")
            return ActionResult(kind=kind, message=text.strip())
    except Exception as exc:  # defensive: model output must never crash the UI
        return _invalid(f"Could not interpret the model's answer ({type(exc).__name__}).")
    return _invalid("The model returned an unknown kind of answer.")


def run_inspection(df: pd.DataFrame, query: Dict[str, Any]) -> pd.DataFrame:
    """Read-only summaries for ``inspection`` actions."""
    op, column = query.get("op"), query.get("column")
    if op == "preview":
        return df.head(10)
    if op == "column_stats" and column in df.columns:
        series = df[column]
        stats = series.describe().to_frame("value")
        stats.loc["null_count"] = int(series.isna().sum())
        stats.loc["unique"] = int(series.nunique(dropna=True))
        return stats.astype(str)
    return pd.DataFrame({
        "column": [str(c) for c in df.columns],
        "dtype": [str(t) for t in df.dtypes],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "nulls": [int(df[c].isna().sum()) for c in df.columns],
        "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
