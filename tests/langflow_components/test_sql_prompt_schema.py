"""The analyzer prompt must describe exactly what the SQL retriever can query."""
from __future__ import annotations

import re
from pathlib import Path

from retrieval.query_analyzer import _SYSTEM_PROMPT
from retrieval.sql_retriever import _ALLOWED_TABLES, _SAFE_FUNCTIONS

ROOT = Path(__file__).resolve().parents[2]

# Bookkeeping columns deliberately left out of the prompt.
_IGNORED_COLUMNS = {"created_at", "updated_at", "raw_artifact_id", "file_order"}
_NON_COLUMN_STARTS = {"unique", "primary", "foreign", "constraint", "check"}


def _prompt_tables() -> dict[str, set[str]]:
    start = _SYSTEM_PROMPT.index("=== Schema PostgreSQL")
    end = _SYSTEM_PROMPT.index("=== Quy tắc SQL ===")
    block = re.sub(r"--[^\n]*", "", _SYSTEM_PROMPT[start:end])
    tables: dict[str, set[str]] = {}
    for name, body in re.findall(r"([a-z_]+)\(([^()]*)\)", block):
        tables[name] = {part.split()[0] for part in body.split(",") if part.strip()}
    return tables


def _real_tables() -> dict[str, set[str]]:
    sql = (ROOT / "schemas" / "postgresql_schema.sql").read_text(encoding="utf-8")
    tables: dict[str, set[str]] = {}
    for name, body in re.findall(
        r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", sql, flags=re.DOTALL
    ):
        cols = set()
        for line in body.splitlines():
            line = line.split("--")[0].strip()
            if line and line.split()[0].lower() not in _NON_COLUMN_STARTS:
                cols.add(line.split()[0])
        tables[name] = cols
    return tables


def test_prompt_lists_exactly_the_queryable_tables():
    assert set(_prompt_tables()) == _ALLOWED_TABLES


def test_prompt_columns_match_postgres_schema():
    real = _real_tables()
    for table, prompt_cols in _prompt_tables().items():
        expected = real[table] - _IGNORED_COLUMNS
        assert prompt_cols == expected, (
            f"{table}: missing in prompt {sorted(expected - prompt_cols)}, "
            f"not in schema {sorted(prompt_cols - expected)}"
        )


def test_prompt_functions_are_all_allowed_by_the_retriever():
    line = next(l for l in _SYSTEM_PROMPT.splitlines() if l.startswith("- CHỈ dùng các hàm:"))
    names = {n.lower() for n in re.findall(r"\b[A-Z][A-Z_]+\b", line.split(":", 1)[1])}
    assert names, "function list not found"
    assert names <= _SAFE_FUNCTIONS, sorted(names - _SAFE_FUNCTIONS)
