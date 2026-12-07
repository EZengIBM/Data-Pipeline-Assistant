"""Safe scalar formulas for derived columns.

A formula is a restricted SQLite scalar expression such as ``ht_m * 3.28084`` or
``ROUND("unit price" * qty, 2)``. The grammar matches what the training corpus was verified against:
column references, numbers, string literals, ``+ - * / %``, comparisons, parentheses and a short
function allowlist. Nothing else (no subqueries, statements, comments or other functions) is accepted.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Iterable, List, Optional

import pandas as pd

ALLOWED_FUNCTIONS = {"ROUND", "ABS", "COALESCE", "NULLIF", "IIF", "POWER", "CAST"}
CAST_TYPES = {"REAL", "INTEGER", "INT", "NUMERIC", "FLOAT", "DOUBLE", "TEXT"}  # only valid right after "AS" inside CAST
ALLOWED_KEYWORDS = {"NULL", "TRUE", "FALSE"}
MAX_LENGTH = 1000

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<num>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+)
      | (?P<qid>"[^"]+")
      | (?P<str>'[^']*')
      | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<op><>|!=|>=|<=|=|>|<|\+|-|\*|/|%|\(|\)|,)
    )""",
    re.VERBOSE,
)


def _tokenize(expression: str) -> List[tuple]:
    tokens, pos = [], 0
    text = expression.rstrip()
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match or match.end() == pos:
            raise ValueError(f"Unsupported character in formula near {text[pos:pos + 10]!r}")
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")


def quote_known_columns(expression: str, columns: Iterable[str]) -> str:
    """Wrap column names that need quoting (spaces, symbols) in double quotes when a model wrote them bare.

    Matching ignores leading/trailing spaces in the real column name and never touches text that is already
    inside quotes. Plain identifiers are left alone."""
    if not isinstance(expression, str):
        return expression
    lookup = {}
    for name in columns:
        if isinstance(name, str) and name.strip() and not _PLAIN_NAME.match(name) and '"' not in name:
            lookup.setdefault(name.strip(), name)
            lookup[name] = name
    if not lookup:
        return expression
    keys = sorted(lookup, key=len, reverse=True)  # longest first so "Patient Weight (kg)" beats "Weight"
    pattern = re.compile(r"(?<![\w\"])(?:" + "|".join(re.escape(k) for k in keys) + r")(?![\w\"])")
    parts = re.split(r"(\"[^\"]*\"|'[^']*')", expression)  # odd entries are already-quoted spans
    for i in range(0, len(parts), 2):
        parts[i] = pattern.sub(lambda m: '"' + lookup[m.group(0)] + '"', parts[i])
    return "".join(parts)


def validate_formula(expression: str, columns: Optional[Iterable[str]] = None) -> List[str]:
    """Check an expression against the grammar and return the columns it references.

    With ``columns`` given, every column reference must be one of them. Without it (used when
    exporting an already-accepted plan) only the structure is checked.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Formula is empty")
    if len(expression) > MAX_LENGTH:
        raise ValueError("Formula is too long")
    if ";" in expression or "--" in expression or "/*" in expression or "*/" in expression:
        raise ValueError("Statement separators and SQL comments are not allowed in a formula")
    known = set(columns) if columns is not None else None
    tokens = _tokenize(expression)
    referenced: List[str] = []
    depth = 0
    uses_cast = any(k == "id" and v.upper() == "CAST" for k, v in tokens)
    for i, (kind, value) in enumerate(tokens):
        if kind == "op":
            if value == "(":
                depth += 1
            elif value == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError("Unbalanced parentheses in formula")
        elif kind == "qid":
            name = value[1:-1]
            if known is not None and name not in known:
                raise ValueError(f"Unknown column in formula: {name}")
            referenced.append(name)
        elif kind == "id":
            is_call = i + 1 < len(tokens) and tokens[i + 1] == ("op", "(")
            if is_call:
                if value.upper() not in ALLOWED_FUNCTIONS:
                    raise ValueError(f"Function not allowed in formula: {value}")
            elif value.upper() in ALLOWED_KEYWORDS:
                continue
            elif uses_cast and (value.upper() == "AS" or (
                    i > 0 and tokens[i - 1][0] == "id" and tokens[i - 1][1].upper() == "AS"
                    and value.upper() in CAST_TYPES)):
                continue
            else:
                if known is not None and value not in known:
                    raise ValueError(f"Unknown column in formula: {value}")
                referenced.append(value)
    if depth != 0:
        raise ValueError("Unbalanced parentheses in formula")
    return list(dict.fromkeys(referenced))


def evaluate_formula(df: pd.DataFrame, expression: str) -> pd.Series:
    """Evaluate a validated formula for every row of ``df``; the result is aligned to ``df.index``."""
    validate_formula(expression, df.columns)
    # Integer columns become floats so that "qty / 2" does not truncate the way SQLite integer division does.
    table = df.copy()
    for col in table.columns:
        if pd.api.types.is_integer_dtype(table[col]) and not pd.api.types.is_bool_dtype(table[col]):
            table[col] = table[col].astype("float64")
    con = sqlite3.connect(":memory:")
    try:
        table.to_sql("input", con, index=False)
        values = pd.read_sql_query(f"SELECT ({expression}) AS value FROM input ORDER BY rowid", con)["value"]
    finally:
        con.close()
    return pd.Series(values.to_numpy(), index=df.index)
