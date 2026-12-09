"""Dataset profiler for data quality assessment and anomaly detection."""

import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from core.schema import ColumnProfile, DatasetProfile

NULL_SENTINELS = {
    "", " ", "na", "n/a", "none", "null", "nil", "-", "--", "?", "nan", "missing", "unknown"
}


def is_non_standard_column_name(name: str) -> bool:
    """Check if column name contains spaces, special chars or mixed casing."""
    return bool(re.search(r"[^a-zA-Z0-9_]", name) or not name.islower())


_NUMBER_TOKEN = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")


def _is_number_with_text(value: str) -> bool:
    """True for a measurement with a short label around one number: '110 kg', '72.5kg', 'Age: 45 yrs'.
    The number must sit at the start or end of the cell, so ids like 'A12B' and dates are not matched."""
    found = _NUMBER_TOKEN.findall(value.replace(",", ""))
    if len(found) != 1:
        return False
    rest = _NUMBER_TOKEN.sub("", value.replace(",", "")).strip()
    if not rest or len(rest) > 12 or any(ch.isdigit() for ch in rest):
        return False
    unsigned = value.strip().lstrip("-$")
    return bool(re.match(r"^[\d.]", unsigned) or re.search(r"\d$", unsigned))


def detect_string_issues(series: pd.Series) -> Tuple[int, int, bool, bool, bool]:
    """
    Inspect string series for:
    - blank/sentinel nulls
    - leading/trailing whitespace
    - mixed casing
    - potential numeric data stored as text
    - potential date data stored as text
    """
    blank_count = 0
    whitespace_count = 0
    mixed_casing = False
    potential_numeric = False
    potential_date = False

    str_values = [str(v) for v in series.dropna() if not pd.isna(v)]
    if not str_values:
        return blank_count, whitespace_count, mixed_casing, potential_numeric, potential_date

    sample = str_values[:200]
    casing_seen = set()
    num_matches = 0
    date_matches = 0

    for val in sample:
        stripped = val.strip()
        lower_val = stripped.lower()

        if lower_val in NULL_SENTINELS:
            blank_count += 1

        if val != stripped:
            whitespace_count += 1

        # Placeholders like N/A vs n/a say nothing about a column's casing, so they are not counted
        if stripped and lower_val not in NULL_SENTINELS and any(c.isalpha() for c in stripped):
            if stripped.isupper():
                casing_seen.add("UPPER")
            elif stripped.islower():
                casing_seen.add("lower")
            elif stripped.istitle():
                casing_seen.add("Title")
            else:
                casing_seen.add("Mixed")

        # Check numeric pattern (e.g., "$1,234.50", "45.2%")
        clean_num = re.sub(r"[\$,% ]", "", stripped)
        if clean_num and re.match(r"^-?\d+(\.\d+)?$", clean_num):
            num_matches += 1
        elif _is_number_with_text(stripped):
            num_matches += 1

        # Check date pattern (e.g. YYYY-MM-DD, MM/DD/YYYY, DD-Mon-YYYY)
        if re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$", stripped):
            date_matches += 1

    if len(casing_seen) > 1:
        mixed_casing = True

    if sample and (num_matches / len(sample)) >= 0.7:
        potential_numeric = True

    if sample and (date_matches / len(sample)) >= 0.7:
        potential_date = True

    return blank_count, whitespace_count, mixed_casing, potential_numeric, potential_date


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Analyze a DataFrame and produce a comprehensive DatasetProfile."""
    row_count = len(df)
    column_count = len(df.columns)

    if row_count == 0:
        return DatasetProfile(
            row_count=0,
            column_count=column_count,
            columns=[],
            duplicate_rows=0,
            total_null_cells=0,
            summary_issues=["Dataset is empty."],
            sample_head_10=[]
        )

    duplicate_rows = int(df.duplicated().sum())
    columns_profile: List[ColumnProfile] = []
    total_null_cells = 0
    summary_issues: List[str] = []

    # Check for unnormalized column names
    unnormalized_cols = [c for c in df.columns if is_non_standard_column_name(str(c))]
    if unnormalized_cols:
        summary_issues.append(f"{len(unnormalized_cols)} column(s) have spaces, symbols, or unstandardized casing.")

    if duplicate_rows > 0:
        summary_issues.append(f"Found {duplicate_rows} duplicate row(s) ({duplicate_rows / row_count:.1%}).")

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        null_count = int(series.isna().sum())
        total_null_cells += null_count
        null_pct = round((null_count / row_count) * 100, 2) if row_count > 0 else 0.0

        issues: List[str] = []
        blank_count = 0

        if is_non_standard_column_name(str(col)):
            issues.append("unnormalized_name")

        if null_count > 0:
            issues.append("contains_nulls")

        # In pandas 2 / 3, columns can be object, string, StringDtype, or mixed
        if (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or dtype_str.startswith("str")
        ):
            b_cnt, ws_cnt, mixed_case, pot_num, pot_date = detect_string_issues(series)
            blank_count = b_cnt
            if ws_cnt > 0:
                issues.append("leading_trailing_whitespace")
            # Letters in a numeric or date column come from placeholders like "N/A", so casing is not an issue there
            if mixed_case and not pot_num and not pot_date:
                issues.append("inconsistent_casing")
            if pot_num:
                issues.append("numeric_as_text")
            if pot_date:
                issues.append("date_as_text")
            if blank_count > 0:
                issues.append("sentinel_null_values")

        unique_count = int(series.nunique(dropna=False))
        sample_vals = [None if pd.isna(v) else str(v) for v in series.dropna().head(5).tolist()]
        if "str" in dtype_str.lower() or "obj" in dtype_str.lower():
            distinct_vals = series.dropna().astype(str).drop_duplicates().head(10).tolist()
            sample_vals = distinct_vals

        col_prof = ColumnProfile(
            name=str(col),
            dtype=dtype_str,
            total_count=row_count,
            null_count=null_count,
            null_pct=null_pct,
            blank_count=blank_count,
            unique_count=unique_count,
            sample_values=sample_vals,
            issues=issues
        )
        columns_profile.append(col_prof)

    # General issues aggregation
    cols_with_nulls = [c.name for c in columns_profile if "contains_nulls" in c.issues or "sentinel_null_values" in c.issues]
    if cols_with_nulls:
        summary_issues.append(f"{len(cols_with_nulls)} column(s) contain missing or sentinel null values.")

    cols_with_ws = [c.name for c in columns_profile if "leading_trailing_whitespace" in c.issues]
    if cols_with_ws:
        summary_issues.append(f"{len(cols_with_ws)} text column(s) contain untrimmed whitespace.")

    cols_with_type_mismatch = [c.name for c in columns_profile if "numeric_as_text" in c.issues or "date_as_text" in c.issues]
    if cols_with_type_mismatch:
        summary_issues.append(f"{len(cols_with_type_mismatch)} column(s) have uncast date or numeric text.")

    sample_head_10 = df.head(10).fillna("").to_dict(orient="records")

    return DatasetProfile(
        row_count=row_count,
        column_count=column_count,
        columns=columns_profile,
        duplicate_rows=duplicate_rows,
        total_null_cells=total_null_cells,
        summary_issues=summary_issues,
        sample_head_10=sample_head_10
    )


def _json_to_dataframe(payload: Any) -> pd.DataFrame:
    """Flatten parsed JSON into a table. Accepts a list of records, a dict wrapping one list of records
    (e.g. {"data": [...]}), a dict of equal-length columns, or a single record."""
    if isinstance(payload, dict):
        list_keys = [k for k, v in payload.items() if isinstance(v, list) and v and all(isinstance(i, dict) for i in v)]
        if len(list_keys) == 1:
            payload = payload[list_keys[0]]
        elif all(isinstance(v, list) for v in payload.values()) and payload:
            return pd.DataFrame(payload)
        else:
            payload = [payload]
    if isinstance(payload, list):
        if payload and not all(isinstance(i, dict) for i in payload):
            return pd.DataFrame({"value": payload})
        # json_normalize flattens nested objects into dotted column names such as "address.city"
        return pd.json_normalize(payload)
    raise ValueError("JSON must contain a list of records or an object of columns")


def load_dataset_from_file(file_obj, filename: str) -> pd.DataFrame:
    """Load a dataset from uploaded file object safely."""
    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        return pd.read_csv(file_obj)
    elif lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    elif lower_name.endswith(".parquet"):
        return pd.read_parquet(file_obj)
    elif lower_name.endswith((".jsonl", ".ndjson")):
        import json
        raw = file_obj.read() if hasattr(file_obj, "read") else open(file_obj, "rb").read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig")
        return _json_to_dataframe([json.loads(line) for line in raw.splitlines() if line.strip()])
    elif lower_name.endswith(".json"):
        import json
        raw = file_obj.read() if hasattr(file_obj, "read") else open(file_obj, "rb").read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            # Newline-delimited JSON saved with a .json extension
            payload = [json.loads(line) for line in raw.splitlines() if line.strip()]
        df = _json_to_dataframe(payload)
        if df.empty:
            raise ValueError("JSON file contains no records")
        return df
    else:
        return pd.read_csv(file_obj)
