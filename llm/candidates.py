"""
Context-aware recommendation candidates derived from a dataset profile.

Every candidate is tied to real columns, issues, or secondary tables in the current dataset,
so the pool is relevant to that data rather than generic. The generators are deterministic
and do not require the LLM; the model's suggestions are merged on top of this pool.
"""

import re
import uuid
from typing import Dict, List, Optional

from core.schema import (
    DatasetProfile,
    OpType,
    ProposalCard,
    TransformOp,
)

NAME_PATTERN = re.compile(r"name", re.IGNORECASE)
DATE_HINT = re.compile(r"date|_at$|\bdate\b", re.IGNORECASE)
MONEY_HINT = re.compile(r"\$|price|cost|spend|billed|covered|copay|amount|total", re.IGNORECASE)
CATEGORY_HINT = re.compile(r"status|tier|category|state|carrier|speed|ward|severity|provider|medication|location|level", re.IGNORECASE)


def _card(section: str, title: str, reason: str, impact: str, op_type: OpType, params: dict, rows: int) -> ProposalCard:
    category = {"clean": "cleaning", "features": "feature_engineering", "join": "join"}[section]
    return ProposalCard(
        id=f"cand_{section}_{uuid.uuid4().hex[:8]}",
        title=title,
        reason=reason,
        measured_impact=impact,
        category=category,
        op=TransformOp(op_type=op_type, params=params),
        estimated_rows_affected=rows,
    )


ID_HINT = re.compile(r"\bid\b|#|number|\bno\b|code|sku", re.IGNORECASE)


def _is_numeric_like(col) -> bool:
    return "numeric_as_text" in col.issues or col.dtype.startswith(("int", "float"))


def _is_measure(col) -> bool:
    """A numeric column that is a quantity or amount, not an identifier."""
    return _is_numeric_like(col) and not ID_HINT.search(col.name)


def _snake(name: str) -> str:
    """Lowercase snake_case with symbols removed, e.g. 'Order ID #' -> 'order_id'."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return cleaned or "column"


def clean_candidates(profile: DatasetProfile) -> List[ProposalCard]:
    """One cleaning option per affected column, plus dataset-level options."""
    cards: List[ProposalCard] = []
    rows = profile.row_count

    if profile.duplicate_rows > 0:
        cards.append(_card("clean", "Remove Duplicate Rows",
                           f"{profile.duplicate_rows} exact duplicate row(s) in this dataset.",
                           f"Removes {profile.duplicate_rows} row(s)", OpType.DEDUPLICATE, {}, profile.duplicate_rows))

    for col in profile.columns:
        name = col.name
        if "unnormalized_name" in col.issues:
            cards.append(_card("clean", f"Rename '{name}' to snake_case",
                               f"'{name}' has spaces, symbols, or mixed casing.",
                               "Makes the column safe for SQL and scripts",
                               OpType.RENAME_COLUMN, {"mapping": {name: _snake(name)}}, rows))
        if "sentinel_null_values" in col.issues:
            cards.append(_card("clean", f"Convert placeholder text in '{name}' to missing",
                               f"'{name}' contains placeholders such as N/A, -, or missing.",
                               f"Turns {col.blank_count} sampled placeholder(s) into true nulls",
                               OpType.STANDARDIZE_NULLS, {"columns": [name]}, col.blank_count))
        if "leading_trailing_whitespace" in col.issues:
            # A renamed column is trimmed under its new name, since the rename runs before the trim
            trim_target = _snake(name) if "unnormalized_name" in col.issues else name
            cards.append(_card("clean", f"Trim whitespace in '{trim_target}'",
                               f"'{trim_target}' has leading or trailing spaces that break joins and grouping.",
                               "Removes padding so values match exactly",
                               OpType.TRIM_TEXT, {"columns": [trim_target]}, rows))
        if "inconsistent_casing" in col.issues:
            cards.append(_card("clean", f"Standardize casing in '{name}'",
                               f"'{name}' mixes UPPER, lower, and Title casing.",
                               "One consistent casing for grouping",
                               OpType.STANDARDIZE_CASE, {"columns": [name], "case": "title"}, rows))
        if "numeric_as_text" in col.issues:
            cards.append(_card("clean", f"Cast '{name}' to a number",
                               f"'{name}' holds numbers stored as text (e.g. '$1,200').",
                               "Enables math and aggregation on this column",
                               OpType.CAST_TYPES, {"casts": {name: "float"}}, rows))
        if "date_as_text" in col.issues:
            cards.append(_card("clean", f"Parse '{name}' as dates",
                               f"'{name}' holds dates stored as text.",
                               "Enables date filtering and time-series grouping",
                               OpType.PARSE_DATES, {"columns": [name], "output_format": "%Y-%m-%d"}, rows))
        if "contains_nulls" in col.issues and _is_numeric_like(col):
            cards.append(_card("clean", f"Fill missing values in '{name}' with the median",
                               f"'{name}' is missing {col.null_pct}% of its values.",
                               "Keeps rows that would otherwise drop out of analysis",
                               OpType.FILL_NULLS, {"columns": [name], "strategy": "median"}, col.null_count))
        if "contains_nulls" in col.issues and not _is_numeric_like(col):
            cards.append(_card("clean", f"Drop rows missing '{name}'",
                               f"'{name}' is missing {col.null_pct}% of its values.",
                               "Removes rows without this key field",
                               OpType.DROP_NULLS, {"columns": [name], "how": "any"}, col.null_count))
    return cards


def feature_candidates(profile: DatasetProfile) -> List[ProposalCard]:
    """Features built from this dataset's numeric and date columns."""
    cards: List[ProposalCard] = []
    rows = profile.row_count
    numeric = [c.name for c in profile.columns if _is_measure(c)]
    money = [n for n in numeric if MONEY_HINT.search(n)]
    dates = [c.name for c in profile.columns if DATE_HINT.search(c.name)]
    by_lower = {c.name.lower(): c.name for c in profile.columns}

    for a in numeric:
        for b in numeric:
            if a == b:
                continue
            if MONEY_HINT.search(a) and not MONEY_HINT.search(b):
                cards.append(_card("features", f"{a} per {b}",
                                   f"Ratio of '{a}' to '{b}' shows relative value for each record.",
                                   "New ratio column for comparison",
                                   OpType.ENGINEER_FEATURE,
                                   {"new_column": f"{a} per {b}".lower().replace(" ", "_"),
                                    "expression_type": "ratio", "source_columns": [a, b]}, rows))
    for a in money:
        for b in money:
            if a < b:
                cards.append(_card("features", f"Difference between '{a}' and '{b}'",
                                   f"Gap between two money columns in this dataset.",
                                   "New difference column",
                                   OpType.ENGINEER_FEATURE,
                                   {"new_column": f"{a}_minus_{b}".lower().replace(" ", "_"),
                                    "expression_type": "difference", "source_columns": [a, b]}, rows))
    for d in dates:
        cards.append(_card("features", f"Days since '{d}'",
                           f"Age of each record measured from '{d}'.",
                           "New recency column in days",
                           OpType.ENGINEER_FEATURE,
                           {"new_column": f"days_since_{d}".lower().replace(" ", "_"),
                            "expression_type": "date_diff", "source_columns": [d]}, rows))
    for n in numeric:
        if MONEY_HINT.search(n):
            cards.append(_card("features", f"High / Low flag for '{n}'",
                               f"Splits records by '{n}' around a threshold.",
                               "New category column",
                               OpType.ENGINEER_FEATURE,
                               {"new_column": f"{n}_level".lower().replace(" ", "_"),
                                "expression_type": "bucket", "source_columns": [n],
                                "threshold": 0, "low_label": "Low", "high_label": "High"}, rows))
    # Generic pairwise products need no knowledge of the data, so they are the weakest idea and come last
    for a in numeric:
        if len(numeric) >= 2:
            for b in numeric:
                if a < b and a not in money and b not in money:
                    cards.append(_card("features", f"Product of '{a}' and '{b}'",
                                       f"Combined effect of '{a}' and '{b}'.",
                                       "New product column",
                                       OpType.ENGINEER_FEATURE,
                                       {"new_column": f"{a}_x_{b}".lower().replace(" ", "_"),
                                        "expression_type": "product", "source_columns": [a, b]}, rows))
    return cards


def join_candidates(profile: DatasetProfile, secondary_profiles: Optional[Dict[str, DatasetProfile]]) -> List[ProposalCard]:
    """One join per secondary table, on each key column they share with this dataset."""
    cards: List[ProposalCard] = []
    if not secondary_profiles:
        return cards
    primary_names = {c.name for c in profile.columns}
    for table_name, sec in secondary_profiles.items():
        sec_names = {c.name for c in sec.columns}
        shared = sorted(primary_names & sec_names)
        for key in shared:
            cards.append(_card("join", f"Join '{table_name}' on '{key}'",
                               f"'{key}' appears in both this dataset and '{table_name}'.",
                               f"Adds {len(sec.columns) - 1} column(s) from '{table_name}'",
                               OpType.JOIN_DATASETS,
                               {"right_table_name": table_name, "left_on": [key], "right_on": [key], "how": "left"},
                               profile.row_count))
    return cards


def build_candidate_pool(
    profile: DatasetProfile,
    secondary_profiles: Optional[Dict[str, DatasetProfile]] = None,
) -> Dict[str, List[ProposalCard]]:
    """All context-aware candidates for the three UI sections."""
    return {
        "clean": clean_candidates(profile),
        "features": feature_candidates(profile),
        "join": join_candidates(profile, secondary_profiles),
    }
