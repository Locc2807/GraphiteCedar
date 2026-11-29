"""SQL retriever: executes SLM-generated SELECT queries against PostgreSQL."""
from __future__ import annotations

import logging
from typing import Any

import psycopg

logger = logging.getLogger(__name__)

# Tables this retriever is allowed to read.
_ALLOWED_TABLES = {
    "examinations",
    "lab_items",
    "lab_panels",
    "prescriptions",
    "drug_items",
    "image_reports",
}

# Forbidden keywords that must never appear in a SELECT.
_FORBIDDEN_TOKENS = {
    "insert", "update", "delete", "drop", "alter", "truncate",
    "create", "grant", "revoke", "vacuum", "copy", "explain",
    "with", "into", "set",
}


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

        sql_query = analysis.get("sql_query", "") or ""
        if not sql_query:
            # Fallback: generate a default query to fetch recent examinations
            if patient_ref_code:
                intent = analysis.get("intent_classification", "general")
                sql_query = self._fallback_sql(intent, patient_ref_code)
                logger.info("Using fallback SQL query for intent=%s patient=%s", intent, patient_ref_code)
            else:
                logger.warning("SQL retrieval requested but no sql_query provided by SLM.")
                return []

        # Replace $patient_ref_code placeholder if present (SLM may use Cypher-style params)
        if patient_ref_code and "$patient_ref_code" in sql_query:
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
                f"ORDER BY e.date_of_examination DESC LIMIT 500"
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
        """Validate that the SQL is a read-only SELECT against allowed tables."""
        stripped = sql.strip().rstrip(";").strip()
        if not stripped.lower().startswith("select"):
            return False
        # Reject semicolons that would allow statement chaining.
        if ";" in stripped:
            return False
        lowered = stripped.lower()
        for token in _FORBIDDEN_TOKENS:
            if token in lowered:
                return False
        # Ensure at least one allowed table is referenced.
        if not any(tbl in lowered for tbl in _ALLOWED_TABLES):
            return False
        return True

    def _execute(self, sql: str, patient_ref_code: str | None) -> list[dict[str, Any]]:
        """Execute the SELECT and return rows as dicts."""
        with psycopg.connect(self.postgres_dsn, connect_timeout=int(self.connect_timeout)) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                cols = [col.name for col in cur.description]
                return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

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
