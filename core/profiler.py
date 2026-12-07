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

        if stripped and any(c.isalpha() for c in stripped):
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
            if mixed_case:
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


def load_dataset_from_file(file_obj, filename: str) -> pd.DataFrame:
    """Load a dataset from uploaded file object safely."""
    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        return pd.read_csv(file_obj)
    elif lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    elif lower_name.endswith(".parquet"):
        return pd.read_parquet(file_obj)
    else:
        return pd.read_csv(file_obj)
