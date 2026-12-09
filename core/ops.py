"""Transformation and cleaning operations for in-memory ETL pipelines."""

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from core.formula import evaluate_formula, validate_formula
from core.schema import OpType, TransformOp

NULL_SENTINEL_VALUES = {
    "", " ", "na", "n/a", "none", "null", "nil", "-", "--", "?", "nan", "missing", "unknown"
}

# Regular whitespace plus invisible characters (zero-width space/joiners, word joiner, byte-order mark)
# that often come in from copy-pasted or exported text and look like leading/trailing spaces
_WS_PATTERN = r"(?:\s|[\u200b\u200c\u200d\u2060\ufeff])"


def normalize_column_name(col: str) -> str:
    """Normalize a column name: lowercase, alphanumeric and underscores only."""
    s = str(col).strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_").lower()
    return s if s else "col"


def normalize_columns_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize all or selected column names."""
    df_out = df.copy()
    old_cols = list(df_out.columns)
    new_cols = []
    seen = {}
    renamed_count = 0

    for col in old_cols:
        norm = normalize_column_name(col)
        if norm in seen:
            seen[norm] += 1
            norm = f"{norm}_{seen[norm]}"
        else:
            seen[norm] = 0
        if norm != col:
            renamed_count += 1
        new_cols.append(norm)

    df_out.columns = new_cols
    metrics = {
        "columns_renamed": renamed_count,
        "mapping": dict(zip([str(c) for c in old_cols], new_cols))
    }
    return df_out, metrics


def trim_text_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Trim leading and trailing whitespace from string columns."""
    df_out = df.copy()
    target_cols = params.get("columns")
    if not target_cols:
        target_cols = [
            c for c in df_out.columns
            if pd.api.types.is_string_dtype(df_out[c]) or pd.api.types.is_object_dtype(df_out[c])
        ]

    cells_modified = 0
    for col in target_cols:
        if col in df_out.columns:
            series = df_out[col]
            if params.get("collapse_internal"):
                # A run of whitespace becomes ONE space ('a   b' -> 'a b'); the pattern needs the + to match a run
                trimmed = series.apply(lambda x: re.sub(rf"{_WS_PATTERN}+", " ", x).strip() if isinstance(x, str) else x)
            else:
                trimmed = series.apply(lambda x: re.sub(rf"^{_WS_PATTERN}+|{_WS_PATTERN}+$", "", x) if isinstance(x, str) else x)
            diff_mask = (series != trimmed) & series.notna()
            cells_modified += int(diff_mask.sum())
            df_out[col] = trimmed

    return df_out, {"cells_trimmed": cells_modified, "columns_affected": list(target_cols)}


def standardize_nulls_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert sentinel null strings (e.g. 'NA', 'N/A', '-', '?') into true NaN/None."""
    df_out = df.copy()
    target_cols = params.get("columns")
    if not target_cols:
        target_cols = list(df_out.columns)

    sentinels = set(params.get("sentinels", NULL_SENTINEL_VALUES))
    cells_standardized = 0

    for col in target_cols:
        if col in df_out.columns:
            def replace_sentinel(val):
                nonlocal cells_standardized
                if isinstance(val, str) and val.strip().lower() in sentinels:
                    cells_standardized += 1
                    return np.nan
                return val

            df_out[col] = df_out[col].apply(replace_sentinel)

    return df_out, {"nulls_standardized": cells_standardized, "columns_affected": list(target_cols)}


def drop_nulls_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Drop rows containing null values."""
    df_out = df.copy()
    subset = params.get("columns")
    how = params.get("how", "any")

    rows_before = len(df_out)
    if subset:
        valid_subset = [c for c in subset if c in df_out.columns]
        df_out = df_out.dropna(subset=valid_subset, how=how)
    else:
        df_out = df_out.dropna(how=how)

    rows_dropped = rows_before - len(df_out)
    return df_out, {"rows_dropped": rows_dropped, "remaining_rows": len(df_out)}


def fill_nulls_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fill null values using a strategy or explicit value."""
    df_out = df.copy()
    columns = params.get("columns")
    strategy = params.get("strategy", "value")
    fill_value = params.get("value")

    if not columns:
        columns = list(df_out.columns)

    cells_filled = 0
    for col in columns:
        if col in df_out.columns:
            null_count = int(df_out[col].isna().sum())
            if null_count == 0:
                continue

            if strategy == "value":
                df_out[col] = df_out[col].fillna(fill_value)
            elif strategy == "mean" and pd.api.types.is_numeric_dtype(df_out[col]):
                df_out[col] = df_out[col].fillna(df_out[col].mean())
            elif strategy == "median" and pd.api.types.is_numeric_dtype(df_out[col]):
                df_out[col] = df_out[col].fillna(df_out[col].median())
            elif strategy == "mode":
                mode_val = df_out[col].mode()
                if not mode_val.empty:
                    df_out[col] = df_out[col].fillna(mode_val.iloc[0])
            elif strategy == "ffill":
                df_out[col] = df_out[col].ffill()
            elif strategy == "bfill":
                df_out[col] = df_out[col].bfill()

            cells_filled += null_count

    return df_out, {"cells_filled": cells_filled, "strategy": strategy}


def deduplicate_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove duplicate rows."""
    df_out = df.copy()
    subset = params.get("columns")
    keep = params.get("keep", "first")

    rows_before = len(df_out)
    valid_subset = [c for c in subset if c in df_out.columns] if subset else None
    df_out = df_out.drop_duplicates(subset=valid_subset, keep=keep)
    duplicates_removed = rows_before - len(df_out)

    return df_out, {"duplicates_removed": duplicates_removed, "remaining_rows": len(df_out)}


_NUMBER_TOKEN = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")


def _text_to_numeric(series: pd.Series) -> Tuple[pd.Series, int, int]:
    """Parse text to numbers, keeping the number and dropping every other character.

    1. Plain numbers, with $ , % and spaces stripped ('$1,234.50' -> 1234.5), parse as before.
    2. Otherwise the cell is searched for numbers: exactly one ('110 kg', 'approx. 72.5kg', 'Age: 45 yrs')
       is kept; text with none ('N/A', 'abc') becomes NaN; text with several ('5-10', '110/70', '2024-01-05')
       is ambiguous and also becomes NaN rather than guessing which number was meant.
    Returns (numbers, cells_where_text_was_removed, ambiguous_cells_set_empty)."""
    text = series.astype(str)
    cleaned = text.str.replace(r"[\$,% ]", "", regex=True)
    values = pd.to_numeric(cleaned, errors="coerce").to_numpy(dtype=float, copy=True)
    raw = text.to_numpy()
    present = series.notna().to_numpy()
    removed = ambiguous = 0
    for i in np.flatnonzero(np.isnan(values) & present):
        found = _NUMBER_TOKEN.findall(raw[i].replace(",", ""))
        if len(found) == 1:
            values[i] = float(found[0])
            removed += 1
        elif len(found) > 1:
            ambiguous += 1
    return pd.Series(values, index=series.index), removed, ambiguous


def cast_types_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Cast column types (int, float, string, boolean, numeric_currency)."""
    df_out = df.copy()
    casts = params.get("casts", {})
    success_casts = {}
    text_removed: Dict[str, int] = {}
    ambiguous_cells: Dict[str, int] = {}
    rounded_cells: Dict[str, int] = {}

    for col, target_type in casts.items():
        if col not in df_out.columns:
            continue

        target_type = target_type.lower()
        try:
            if target_type in ("int", "integer", "int64"):
                if pd.api.types.is_string_dtype(df_out[col]) or pd.api.types.is_object_dtype(df_out[col]):
                    numbers, removed, ambiguous = _text_to_numeric(df_out[col])
                    text_removed[col], ambiguous_cells[col] = removed, ambiguous
                elif pd.api.types.is_integer_dtype(df_out[col]):
                    numbers = df_out[col].astype("Int64")
                else:
                    numbers = pd.to_numeric(df_out[col], errors="coerce").astype("float64")
                # Int64 refuses fractions (72.5) and the error was swallowed, leaving the column unchanged.
                # Round to whole numbers instead, and report how many cells lost decimals.
                rounded_cells[col] = int((numbers.notna() & (numbers != numbers.round())).sum())
                df_out[col] = numbers.round().astype("Int64")
            elif target_type in ("float", "numeric", "float64"):
                if pd.api.types.is_string_dtype(df_out[col]) or pd.api.types.is_object_dtype(df_out[col]):
                    df_out[col], removed, ambiguous = _text_to_numeric(df_out[col])
                    text_removed[col], ambiguous_cells[col] = removed, ambiguous
                else:
                    # float64 even for whole numbers: an int64 column cast to "float" used to stay int64
                    df_out[col] = pd.to_numeric(df_out[col], errors="coerce").astype("float64")
            elif target_type in ("str", "string", "text"):
                df_out[col] = df_out[col].astype(str)
            elif target_type in ("bool", "boolean"):
                df_out[col] = df_out[col].map({"true": True, "True": True, 1: True, "1": True,
                                               "false": False, "False": False, 0: False, "0": False})
            success_casts[col] = target_type
        except Exception:
            pass

    metrics: Dict[str, Any] = {"casts_applied": success_casts}
    if any(text_removed.values()):
        metrics["cells_with_text_removed"] = {c: n for c, n in text_removed.items() if n}
    if any(ambiguous_cells.values()):
        metrics["ambiguous_cells_set_empty"] = {c: n for c, n in ambiguous_cells.items() if n}
    if any(rounded_cells.values()):
        metrics["cells_rounded_to_whole_numbers"] = {c: n for c, n in rounded_cells.items() if n}
    return df_out, metrics


def parse_dates_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse string columns into standardized datetime / date strings."""
    df_out = df.copy()
    columns = params.get("columns", [])
    date_format = params.get("format")
    output_format = params.get("output_format", "%Y-%m-%d")

    converted_cols = []
    for col in columns:
        if col in df_out.columns:
            try:
                if date_format:
                    dt_series = pd.to_datetime(df_out[col], format=date_format, errors="coerce")
                else:
                    dt_series = pd.to_datetime(df_out[col], errors="coerce")

                if output_format == "datetime":
                    df_out[col] = dt_series
                else:
                    df_out[col] = dt_series.dt.strftime(output_format)
                converted_cols.append(col)
            except Exception:
                pass

    return df_out, {"dates_parsed": converted_cols, "output_format": output_format}


def standardize_case_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert text casing (lower, upper, title, capitalize)."""
    df_out = df.copy()
    columns = params.get("columns", [])
    casing = params.get("case", "title").lower()

    if not columns:
        columns = [
            c for c in df_out.columns
            if pd.api.types.is_string_dtype(df_out[c]) or pd.api.types.is_object_dtype(df_out[c])
        ]

    modified_count = 0
    for col in columns:
        if col in df_out.columns:
            def transform_c(val):
                nonlocal modified_count
                if isinstance(val, str):
                    modified_count += 1
                    if casing == "lower":
                        return val.lower()
                    elif casing == "upper":
                        return val.upper()
                    elif casing == "title":
                        return val.title()
                    elif casing == "capitalize":
                        return val.capitalize()
                return val

            df_out[col] = df_out[col].apply(transform_c)

    return df_out, {"columns_cased": columns, "case_applied": casing, "cells_affected": modified_count}


def replace_values_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replace exact cell values in a column, e.g. 'N. America' -> 'America'. Matching ignores surrounding spaces."""
    df_out = df.copy()
    column = params.get("column")
    old_value = str(params.get("old_value", "")).strip()
    new_value = params.get("new_value", "")

    if column not in df_out.columns:
        return df_out, {"column": column, "cells_replaced": 0, "status": "column_not_found"}

    mask = df_out[column].apply(lambda v: isinstance(v, str) and v.strip() == old_value)
    cells_replaced = int(mask.sum())
    df_out.loc[mask, column] = new_value
    return df_out, {"column": column, "old_value": old_value, "new_value": new_value, "cells_replaced": cells_replaced}


def rename_column_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rename specific columns."""
    df_out = df.copy()
    mapping = params.get("mapping", {})
    valid_mapping = {k: v for k, v in mapping.items() if k in df_out.columns}
    df_out = df_out.rename(columns=valid_mapping)
    return df_out, {"renamed_columns": valid_mapping}


def filter_rows_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter rows using safe expression or column comparison."""
    df_out = df.copy()
    column = params.get("column")
    operator = params.get("operator", "==")
    value = params.get("value")

    rows_before = len(df_out)
    if column and column in df_out.columns:
        if operator in ("is_null", "is_not_null"):
            # Keep the rows that do (is_not_null) or don't (is_null) have a value. A missing value is a true null
            # or text that is only a placeholder ('N/A', '-', '?', blank); the same sentinels standardize_nulls uses.
            missing = df_out[column].isna() | df_out[column].map(
                lambda v: isinstance(v, str) and v.strip().lower() in NULL_SENTINEL_VALUES)
            df_out = df_out[missing] if operator == "is_null" else df_out[~missing]
        elif operator == "==":
            df_out = df_out[df_out[column] == value]
        elif operator == "!=":
            df_out = df_out[df_out[column] != value]
        elif operator == ">":
            df_out = df_out[df_out[column] > value]
        elif operator == ">=":
            df_out = df_out[df_out[column] >= value]
        elif operator == "<":
            df_out = df_out[df_out[column] < value]
        elif operator == "<=":
            df_out = df_out[df_out[column] <= value]
        elif operator == "in" and isinstance(value, list):
            df_out = df_out[df_out[column].isin(value)]
        elif operator == "not in" and isinstance(value, list):
            df_out = df_out[~df_out[column].isin(value)]
        elif operator == "contains" and isinstance(value, str):
            df_out = df_out[df_out[column].astype(str).str.contains(value, na=False, regex=False)]

    rows_filtered = rows_before - len(df_out)
    return df_out, {"rows_filtered_out": rows_filtered, "remaining_rows": len(df_out)}


_CURRENCY_CODE = re.compile(r"\b(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|CNY)\b", re.IGNORECASE)


def _to_number(series: pd.Series) -> pd.Series:
    """Parse messy money/quantity text: strips $, currency codes, spaces, and thousands separators.
    A comma followed by exactly two digits at the end is a decimal comma ('1749,00' -> 1749.00);
    other commas are thousands separators ('1,567,903.04' -> 1567903.04)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip()
    text = text.str.replace(_CURRENCY_CODE, "", regex=True).str.replace(r"[\$\s]", "", regex=True)
    decimal_comma = text.str.fullmatch(r"-?\d+,\d{2}")
    text = text.where(~decimal_comma, text.str.replace(",", ".", regex=False))
    text = text.str.replace(",", "", regex=False)
    return pd.to_numeric(text.where(series.notna()), errors="coerce")



def engineer_feature_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Create engineered feature columns using mathematical ratios, differences,
    date arithmetic, text combinations, or category binning.
    """
    df_out = df.copy()
    new_col = params.get("new_column", "new_feature")
    expr_type = params.get("expression_type", "ratio")
    cols = params.get("source_columns", [])

    if expr_type == "formula":
        # Free-form arithmetic such as "ht_m * 3.28084"; validated against an allowlisted grammar (core/formula.py)
        expression = params.get("expression", "")
        cols = validate_formula(expression, df_out.columns)
        df_out[new_col] = evaluate_formula(df_out, expression)

    elif expr_type == "ratio" and len(cols) >= 2:
        num_col, den_col = cols[0], cols[1]
        if num_col in df_out.columns and den_col in df_out.columns:
            s_num = _to_number(df_out[num_col]).fillna(0)
            s_den = _to_number(df_out[den_col]).replace(0, np.nan)
            df_out[new_col] = (s_num / s_den).round(4)

    elif expr_type == "difference" and len(cols) >= 2:
        c1, c2 = cols[0], cols[1]
        if c1 in df_out.columns and c2 in df_out.columns:
            s1 = _to_number(df_out[c1]).fillna(0)
            s2 = _to_number(df_out[c2]).fillna(0)
            df_out[new_col] = s1 - s2

    elif expr_type == "sum" and len(cols) >= 2:
        valid_cols = [c for c in cols if c in df_out.columns]
        if valid_cols:
            df_out[new_col] = df_out[valid_cols].apply(_to_number).sum(axis=1)

    elif expr_type == "product" and len(cols) >= 2:
        c1, c2 = cols[0], cols[1]
        if c1 in df_out.columns and c2 in df_out.columns:
            s1 = _to_number(df_out[c1]).fillna(0)
            s2 = _to_number(df_out[c2]).fillna(0)
            df_out[new_col] = s1 * s2

    elif expr_type == "combine_text" and len(cols) >= 2:
        sep = params.get("separator", " - ")
        valid_cols = [c for c in cols if c in df_out.columns]
        if valid_cols:
            df_out[new_col] = df_out[valid_cols].astype(str).agg(sep.join, axis=1)

    elif expr_type == "date_diff" and len(cols) >= 1:
        d_col = cols[0]
        if d_col in df_out.columns:
            dt_series = pd.to_datetime(df_out[d_col], errors="coerce")
            now = pd.Timestamp.now()
            df_out[new_col] = (now - dt_series).dt.days

    elif expr_type == "bucket" and len(cols) >= 1:
        b_col = cols[0]
        threshold = params.get("threshold", 0)
        low_label = params.get("low_label", "Low")
        high_label = params.get("high_label", "High")
        if b_col in df_out.columns:
            num_series = pd.to_numeric(df_out[b_col], errors="coerce").fillna(0)
            df_out[new_col] = np.where(num_series >= threshold, high_label, low_label)

    return df_out, {"created_column": new_col, "expression_type": expr_type, "source_columns": cols}


def join_datasets_op(
    df: pd.DataFrame,
    params: Dict[str, Any],
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Join current DataFrame with a secondary dataset on matching key(s).
    """
    df_out = df.copy()
    right_table_name = params.get("right_table_name", "")
    left_on = params.get("left_on", [])
    right_on = params.get("right_on", [])
    how = params.get("how", "left")

    right_df = None
    if context_tables and right_table_name in context_tables:
        right_df = context_tables[right_table_name]
    elif "right_data" in params and isinstance(params["right_data"], list):
        right_df = pd.DataFrame(params["right_data"])

    if right_df is None:
        # Dry-run or standalone fallback: add placeholder columns if specified
        cols_to_add = params.get("columns_to_include", [f"{right_table_name}_info"])
        for col in cols_to_add:
            if col not in df_out.columns:
                df_out[col] = "joined_record"
        return df_out, {"joined_table": right_table_name, "join_type": how, "status": "simulated_join"}

    # Perform actual merge
    if isinstance(left_on, str):
        left_on = [left_on]
    if isinstance(right_on, str):
        right_on = [right_on]

    # Validate keys
    valid_left = [c for c in left_on if c in df_out.columns]
    valid_right = [c for c in right_on if c in right_df.columns]

    if valid_left and valid_right and len(valid_left) == len(valid_right):
        rows_before = len(df_out)
        cols_before = len(df_out.columns)
        merged_df = pd.merge(df_out, right_df, left_on=valid_left, right_on=valid_right, how=how)
        rows_after = len(merged_df)
        cols_after = len(merged_df.columns)
        return merged_df, {
            "joined_table": right_table_name,
            "join_type": how,
            "keys": dict(zip(valid_left, valid_right)),
            "new_columns_added": cols_after - cols_before,
            "rows_result": rows_after
        }

    return df_out, {"warning": "Join keys could not be matched", "status": "unmodified"}


OP_REGISTRY = {
    OpType.NORMALIZE_COLUMNS: normalize_columns_op,
    OpType.TRIM_TEXT: trim_text_op,
    OpType.STANDARDIZE_NULLS: standardize_nulls_op,
    OpType.DROP_NULLS: drop_nulls_op,
    OpType.FILL_NULLS: fill_nulls_op,
    OpType.DEDUPLICATE: deduplicate_op,
    OpType.CAST_TYPES: cast_types_op,
    OpType.PARSE_DATES: parse_dates_op,
    OpType.STANDARDIZE_CASE: standardize_case_op,
    OpType.REPLACE_VALUES: replace_values_op,
    OpType.RENAME_COLUMN: rename_column_op,
    OpType.FILTER_ROWS: filter_rows_op,
    OpType.ENGINEER_FEATURE: engineer_feature_op,
    OpType.JOIN_DATASETS: join_datasets_op,
}


def apply_op(
    df: pd.DataFrame,
    op: TransformOp,
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute a single TransformOp against a DataFrame."""
    handler = OP_REGISTRY.get(op.op_type)
    if not handler:
        raise ValueError(f"Unsupported operation type: {op.op_type}")
    return handler(df, op.params, context_tables)


def simulate_step(
    df: pd.DataFrame,
    op: TransformOp,
    sample_size: int = 10,
    context_tables: Optional[Dict[str, pd.DataFrame]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Simulate an operation on a sample slice of the dataframe for before/after preview.
    """
    sample_df = df.head(sample_size).copy()
    before_sample = sample_df.copy()
    after_sample, metrics = apply_op(sample_df, op, context_tables)
    return before_sample, after_sample, metrics


def generate_sql_for_op(table_name: str, op: TransformOp, current_columns: List[str]) -> str:
    """Generate SQL representation of the operation (used for the SQL export)."""
    op_type = op.op_type
    params = op.params

    if op_type == OpType.NORMALIZE_COLUMNS:
        select_exprs = [f'"{col}" AS "{normalize_column_name(col)}"' for col in current_columns]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.TRIM_TEXT:
        target_cols = set(params.get("columns", current_columns))
        select_exprs = [
            f'TRIM(CAST("{col}" AS VARCHAR)) AS "{col}"' if col in target_cols else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.STANDARDIZE_NULLS:
        target_cols = set(params.get("columns", current_columns))
        select_exprs = []
        for col in current_columns:
            if col in target_cols:
                select_exprs.append(
                    f'CASE WHEN LOWER(TRIM(CAST("{col}" AS VARCHAR))) IN (\'n/a\', \'na\', \'null\', \'none\', \'nan\', \'-\', \'--\', \'?\', \'unknown\', \'missing\', \'\') '
                    f'THEN NULL ELSE "{col}" END AS "{col}"'
                )
            else:
                select_exprs.append(f'"{col}"')
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.DROP_NULLS:
        subset = params.get("columns", current_columns)
        how = params.get("how", "any")
        join_op = " AND " if how == "any" else " OR "
        where_clause = join_op.join([f'"{c}" IS NOT NULL' for c in subset]) if subset else "1=1"
        return f"SELECT * FROM {table_name} WHERE {where_clause}"

    elif op_type == OpType.FILL_NULLS:
        target_cols = set(params.get("columns", current_columns))
        val = params.get("value", 0)
        select_exprs = [
            f'COALESCE("{col}", {repr(val)}) AS "{col}"' if col in target_cols else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.DEDUPLICATE:
        return f"SELECT DISTINCT * FROM {table_name}"

    elif op_type == OpType.CAST_TYPES:
        casts = params.get("casts", {})
        select_exprs = []
        for col in current_columns:
            if col in casts:
                t = casts[col].lower()
                sql_t = "DOUBLE" if t in ("float", "float64", "numeric") else ("BIGINT" if t in ("int", "int64", "integer") else "VARCHAR")
                if sql_t == "VARCHAR":
                    select_exprs.append(f'CAST("{col}" AS VARCHAR) AS "{col}"')
                else:
                    # Plain number after stripping $ , and spaces; otherwise the single number inside the text
                    # ('110 kg' -> 110). Text with no number or several numbers ('5-10') becomes NULL.
                    nocomma = f'REPLACE(CAST("{col}" AS VARCHAR), \',\', \'\')'
                    plain = f'REPLACE(REPLACE(TRIM({nocomma}), \'$\', \'\'), \' \', \'\')'
                    token = r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
                    single = (f"CASE WHEN LEN(REGEXP_EXTRACT_ALL({nocomma}, '{token}')) = 1 "
                              f"THEN REGEXP_EXTRACT({nocomma}, '{token}') END")
                    select_exprs.append(f'TRY_CAST(COALESCE(TRY_CAST({plain} AS DOUBLE), TRY_CAST({single} AS DOUBLE)) AS {sql_t}) AS "{col}"')
            else:
                select_exprs.append(f'"{col}"')
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.PARSE_DATES:
        target_cols = set(params.get("columns", []))
        select_exprs = [
            f'STRFTIME(TRY_CAST("{col}" AS DATE), \'%Y-%m-%d\') AS "{col}"' if col in target_cols else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.STANDARDIZE_CASE:
        target_cols = set(params.get("columns", current_columns))
        casing = params.get("case", "upper").lower()
        fn = "UPPER" if casing == "upper" else "LOWER"
        select_exprs = [
            f'{fn}(CAST("{col}" AS VARCHAR)) AS "{col}"' if col in target_cols else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.REPLACE_VALUES:
        column = params.get("column")
        old_value = str(params.get("old_value", "")).strip().replace("'", "''")
        new_value = str(params.get("new_value", "")).replace("'", "''")
        select_exprs = [
            f'CASE WHEN TRIM(CAST("{col}" AS VARCHAR)) = \'{old_value}\' THEN \'{new_value}\' ELSE "{col}" END AS "{col}"'
            if col == column else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.RENAME_COLUMN:
        mapping = params.get("mapping", {})
        select_exprs = [
            f'"{col}" AS "{mapping[col]}"' if col in mapping else f'"{col}"'
            for col in current_columns
        ]
        return f"SELECT {', '.join(select_exprs)} FROM {table_name}"

    elif op_type == OpType.FILTER_ROWS:
        col = params.get("column", "")
        op_sym = params.get("operator", "==")
        val = params.get("value", "")
        if op_sym in ("is_null", "is_not_null"):
            placeholders = ", ".join(repr(s) for s in sorted(NULL_SENTINEL_VALUES))
            is_missing = f'("{col}" IS NULL OR LOWER(TRIM("{col}")) IN ({placeholders}))'
            return f'SELECT * FROM {table_name} WHERE {"" if op_sym == "is_null" else "NOT "}{is_missing}'
        sql_op = "=" if op_sym == "==" else op_sym
        return f'SELECT * FROM {table_name} WHERE "{col}" {sql_op} {repr(val)}'

    elif op_type == OpType.ENGINEER_FEATURE:
        new_col = params.get("new_column", "new_feature")
        expr_type = params.get("expression_type", "ratio")
        cols = params.get("source_columns", [])
        if expr_type == "formula":
            validate_formula(params.get("expression", ""))
            return f'SELECT *, ({params["expression"]}) AS "{new_col}" FROM {table_name}'
        if expr_type == "ratio" and len(cols) >= 2:
            return f'SELECT *, (TRY_CAST("{cols[0]}" AS DOUBLE) / NULLIF(TRY_CAST("{cols[1]}" AS DOUBLE), 0)) AS "{new_col}" FROM {table_name}'
        elif expr_type == "difference" and len(cols) >= 2:
            return f'SELECT *, (TRY_CAST("{cols[0]}" AS DOUBLE) - TRY_CAST("{cols[1]}" AS DOUBLE)) AS "{new_col}" FROM {table_name}'
        elif expr_type == "sum":
            sum_parts = " + ".join([f'COALESCE(TRY_CAST("{c}" AS DOUBLE), 0)' for c in cols])
            return f'SELECT *, ({sum_parts}) AS "{new_col}" FROM {table_name}'
        elif expr_type == "product" and len(cols) >= 2:
            return f'SELECT *, (COALESCE(TRY_CAST("{cols[0]}" AS DOUBLE), 1) * COALESCE(TRY_CAST("{cols[1]}" AS DOUBLE), 1)) AS "{new_col}" FROM {table_name}'
        elif expr_type == "combine_text" and len(cols) >= 2:
            sep = params.get("separator", " ")
            comb_expr = f" || '{sep}' || ".join([f'CAST("{c}" AS VARCHAR)' for c in cols])
            return f'SELECT *, ({comb_expr}) AS "{new_col}" FROM {table_name}'
        elif expr_type == "bucket":
            thresh = params.get("threshold", 50)
            low_lbl = params.get("low_label", "Low")
            high_lbl = params.get("high_label", "High")
            c = cols[0] if cols else current_columns[0]
            return f'SELECT *, CASE WHEN TRY_CAST("{c}" AS DOUBLE) >= {thresh} THEN \'{high_lbl}\' ELSE \'{low_lbl}\' END AS "{new_col}" FROM {table_name}'

    elif op_type == OpType.JOIN_DATASETS:
        r_table = params.get("right_table_name", "secondary_table")
        left_on = params.get("left_on", ["id"])[0] if isinstance(params.get("left_on"), list) else params.get("left_on", "id")
        right_on = params.get("right_on", ["id"])[0] if isinstance(params.get("right_on"), list) else params.get("right_on", "id")
        how = params.get("how", "LEFT").upper()
        return f'SELECT {table_name}.*, {r_table}.* FROM {table_name} {how} JOIN {r_table} ON {table_name}."{left_on}" = {r_table}."{right_on}"'

    return f"SELECT * FROM {table_name}"
