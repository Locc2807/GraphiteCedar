"""SQL retriever: executes SLM-generated SELECT queries against PostgreSQL."""
from __future__ import annotations

import logging
import re
from typing import Any

import psycopg

logger = logging.getLogger(__name__)

# Tables this retriever is allowed to read. Each one is shadowed at execution
# time by a patient-scoped CTE (see ``_scope_sql``), so the SLM-generated SQL
# can only ever see the rows of the requested patient.
_ALLOWED_TABLES = {
    "examinations",
    "lab_items",
    "lab_panels",
    "prescriptions",
    "drug_items",
    "image_reports",
}

# Whole-word SQL keywords that must never appear in a SELECT.
_FORBIDDEN_WORDS = {
    "insert", "update", "delete", "drop", "alter", "truncate",
    "create", "grant", "revoke", "vacuum", "copy", "explain",
    "with", "into", "set", "call", "do", "execute", "prepare",
    "lock", "listen", "notify", "begin", "commit", "rollback",
    "reset", "show", "analyze", "comment", "refresh", "cluster",
    "reindex", "returning", "public", "information_schema",
}

# Identifiers that may be followed by "(" without being a function call.
_KEYWORDS_BEFORE_PAREN = {
    "select", "from", "where", "and", "or", "not", "on", "in", "exists",
    "any", "all", "some", "as", "by", "when", "then", "else", "case",
    "join", "union", "intersect", "except", "over", "partition", "order",
    "group", "having", "limit", "offset", "using", "between", "like",
    "ilike", "is", "values", "distinct", "filter", "inner", "outer",
    "cross", "full", "natural", "lateral", "end", "numeric", "decimal",
    "varchar", "char", "text", "int", "integer", "bigint", "float",
    "timestamp", "interval",
}

# Read-only, side-effect-free functions the SLM may use.
_SAFE_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "coalesce", "nullif", "lower",
    "upper", "trim", "length", "substr", "substring", "left", "right",
    "round", "ceil", "ceiling", "floor", "abs", "cast", "date_trunc",
    "to_char", "to_date", "extract", "age", "concat", "greatest",
    "least", "row_number", "rank", "dense_rank", "lag", "lead",
    "first_value", "last_value", "string_agg", "array_agg", "now",
    "date",
}

_MAX_ROWS = 200
_STATEMENT_TIMEOUT = "10s"

_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
_WORD_RE = re.compile(r"[a-z_][a-z0-9_]*")
_CALL_RE = re.compile(r"([a-z_][a-z0-9_]*)\s*\(")
_TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*|[(),.]")

# Keywords that end a FROM list at the current parenthesis depth.
_FROM_TERMINATORS = {
    "where", "group", "order", "having", "limit", "offset", "union",
    "intersect", "except", "on", "using", "window", "fetch",
}
# Functions whose parentheses may contain a non-relational FROM.
_FROM_INSIDE_FUNCS = {"extract", "substring", "trim", "overlay", "position"}


class SQLRetriever:
    """Generates and executes SQL against PostgreSQL based on query analysis."""

    def __init__(self, postgres_dsn: str, *, connect_timeout: float = 30.0):
        self.postgres_dsn = postgres_dsn
        self.connect_timeout = connect_timeout

    def retrieve(
        self,
        analysis: dict[str, Any],
        patient_ref_code: str | None,
    ) -> list[dict[str, Any]]:
        """If retrieval_plan.sql is False, return []. Otherwise execute the
        SLM-generated SELECT and convert rows to plain dicts."""
        if not analysis.get("retrieval_plan", {}).get("sql", False):
            return []

        if not patient_ref_code:
            logger.warning("SQL retrieval requires a patient scope; skipping.")
            return []

        sql_query = analysis.get("sql_query", "") or ""
        if not sql_query:
            intent = analysis.get("intent_classification", "general")
            sql_query = self._fallback_sql(intent, patient_ref_code)
            logger.info("Using fallback SQL query for intent=%s patient=%s", intent, patient_ref_code)

        # Replace $patient_ref_code placeholder if present (SLM may use Cypher-style params)
        if "$patient_ref_code" in sql_query:
            safe_ref = patient_ref_code.replace("'", "''")
            sql_query = sql_query.replace("$patient_ref_code", f"'{safe_ref}'")

        if not self._is_safe_select(sql_query):
            logger.warning("Rejected unsafe SQL query: %s", sql_query[:200])
            return []

        try:
            rows = self._execute(sql_query, patient_ref_code)
        except Exception as exc:
            logger.warning("SQL execution failed: %s", exc)
            return []

        return self._rows_to_candidates(rows, sql_query)

    def _fallback_sql(self, intent: str, patient_ref_code: str) -> str:
        """Generate a safe fallback SQL query based on intent."""
        safe_ref = patient_ref_code.replace("'", "''")
        if intent in ("lab_explanation",):
            return (
                f"SELECT li.canonical_name, li.result, li.unit, li.normal_value, "
                f"e.date_of_examination FROM lab_items li "
                f"JOIN examinations e ON li.examination_ref_code = e.examination_ref_code "
                f"WHERE e.patient_ref_code = '{safe_ref}' "
                f"ORDER BY e.date_of_examination DESC LIMIT 50"
            )
        if intent in ("medication_guidance",):
            return (
                f"SELECT di.canonical_drug_name, di.quantity, di.uses, "
                f"e.date_of_examination FROM drug_items di "
                f"JOIN examinations e ON di.examination_ref_code = e.examination_ref_code "
                f"WHERE e.patient_ref_code = '{safe_ref}' "
                f"ORDER BY e.date_of_examination DESC LIMIT 30"
            )
        if intent in ("imaging_interpretation",):
            return (
                f"SELECT ir.action_name, ir.summary, e.date_of_examination "
                f"FROM image_reports ir "
                f"JOIN examinations e ON ir.examination_ref_code = e.examination_ref_code "
                f"WHERE e.patient_ref_code = '{safe_ref}' "
                f"ORDER BY e.date_of_examination DESC LIMIT 20"
            )
        # Default: recent examinations overview
        return (
            f"SELECT examination_ref_code, date_of_examination, diagnose, "
            f"medical_history, pathological, note, examined_by_name, "
            f"blood_pressure_systolic, blood_pressure_diastolic, bmi "
            f"FROM examinations WHERE patient_ref_code = '{safe_ref}' "
            f"ORDER BY date_of_examination DESC LIMIT 20"
        )

    def _is_safe_select(self, sql: str) -> bool:
        """Validate that the SQL is a single read-only SELECT on allowed tables.

        Defence in depth: this is a conservative pre-filter. The hard
        guarantees (patient scope, read-only, no other tables) are enforced
        again at execution time by ``_scope_sql`` and ``_execute``.
        """
        stripped = sql.strip().rstrip(";").strip()
        if not stripped or "\x00" in stripped:
            return False
        # No statement chaining, comments, quoted identifiers, dollar quoting.
        if any(tok in stripped for tok in (";", "--", "/*", '"', "$")):
            return False

        without_literals = _STRING_LITERAL_RE.sub("''", stripped)
        if "'" in without_literals.replace("''", ""):
            return False  # unbalanced quote
        lowered = without_literals.lower()
        if not lowered.startswith("select"):
            return False

        words = set(_WORD_RE.findall(lowered))
        if words & _FORBIDDEN_WORDS:
            return False
        if any(w.startswith("pg_") for w in words):
            return False
        if not words & _ALLOWED_TABLES:
            return False

        if not self._relations_allowed(lowered):
            return False

        # Every "name(" must be a keyword or an allow-listed function.
        for name in _CALL_RE.findall(lowered):
            if name not in _KEYWORDS_BEFORE_PAREN and name not in _SAFE_FUNCTIONS:
                return False
        return True

    @staticmethod
    def _relations_allowed(lowered: str) -> bool:
        """True when every relation after FROM / JOIN / "," is allow-listed."""
        tokens = _TOKEN_RE.findall(lowered)
        in_from = [False]       # per paren depth: inside a FROM list
        ignore_from = [False]   # per paren depth: FROM belongs to extract() etc.
        expect_rel = False
        prev = ""
        for idx, tok in enumerate(tokens):
            if tok == "(":
                in_from.append(False)
                ignore_from.append(prev in _FROM_INSIDE_FUNCS)
                expect_rel = False
            elif tok == ")":
                if len(in_from) > 1:
                    in_from.pop()
                    ignore_from.pop()
                expect_rel = False
            elif tok == ",":
                if in_from[-1]:
                    expect_rel = True
            elif tok in ("from", "join"):
                if tok == "from" and (ignore_from[-1] or prev == "distinct"):
                    pass
                else:
                    in_from[-1] = True
                    expect_rel = True
            elif tok in _FROM_TERMINATORS:
                in_from[-1] = False
                expect_rel = False
            elif tok == "select":
                expect_rel = False
            elif expect_rel and tok != ".":
                nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
                if tok not in _ALLOWED_TABLES or nxt == ".":
                    return False
                expect_rel = False
            prev = tok
        return True

    @staticmethod
    def _scope_sql(sql: str) -> str:
        """Prefix patient-scoped CTEs that shadow every allowed table.

        Inside the returned query, ``examinations`` etc. are views restricted
        to one patient (bound as the first ``%s``). Combined with an empty
        ``search_path``, unshadowed tables simply do not resolve.
        """
        child = ", ".join(
            f"{t} AS (SELECT t.* FROM public.{t} t "
            f"WHERE t.examination_ref_code IN "
            f"(SELECT examination_ref_code FROM examinations))"
            for t in sorted(_ALLOWED_TABLES - {"examinations"})
        )
        ctes = (
            "WITH examinations AS "
            "(SELECT * FROM public.examinations WHERE patient_ref_code = %s), "
            f"{child} "
        )
        # "%" in the user SQL (e.g. LIKE '%x%') must not be read as a placeholder.
        return ctes + sql.strip().rstrip(";").replace("%", "%%")

    def _execute(self, sql: str, patient_ref_code: str) -> list[dict[str, Any]]:
        """Execute the SELECT read-only, scoped to one patient, with a timeout."""
        scoped = self._scope_sql(sql)
        with psycopg.connect(self.postgres_dsn, connect_timeout=int(self.connect_timeout)) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = '{_STATEMENT_TIMEOUT}'")
                cur.execute("SET LOCAL search_path TO ''")
                cur.execute(scoped, (patient_ref_code,))
                cols = [col.name for col in cur.description]
                return [
                    dict(zip(cols, row, strict=True))
                    for row in cur.fetchmany(_MAX_ROWS)
                ]

    def _rows_to_candidates(
        self,
        rows: list[dict[str, Any]],
        sql_query: str,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            text = self._row_to_text(row)
            candidates.append(
                {
                    **row,
                    "text": text,
                    "score": 1.0 - (idx * 0.01),  # mild ordering penalty
                    "source": "sql",
                }
            )
        return candidates

    @staticmethod
    def _row_to_text(row: dict[str, Any]) -> str:
        """Render a row as a human-readable text passage."""
        parts: list[str] = []
        for key, value in row.items():
            if value is None:
                continue
            parts.append(f"{key}: {value}")
        return "; ".join(parts) if parts else "(empty row)"