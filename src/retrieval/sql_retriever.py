"""SQL retriever: executes SLM-generated SELECT queries against PostgreSQL."""
from __future__ import annotations

import logging
from typing import Any

import psycopg

from config.models import QueryAnalysis, RetrievalCandidate

logger = logging.getLogger(__name__)

# Tables this retriever is allowed to read.
_ALLOWED_TABLES = {
    "examinations",
    "lab_items",
    "lab_panels",
    "prescriptions",
    "drug_items",
    "image_reports",
    "clinical_chunks",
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
        analysis: QueryAnalysis,
        patient_ref_code: str | None,
    ) -> list[RetrievalCandidate]:
        """If retrieval_plan.sql is False, return []. Otherwise execute the
        SLM-generated SELECT and convert rows to RetrievalCandidate objects."""
        if not analysis.retrieval_plan.sql:
            return []

        sql_query = getattr(analysis, "sql_query", "") or ""
        if not sql_query:
            logger.warning("SQL retrieval requested but no sql_query provided by SLM.")
            return []

        if not self._is_safe_select(sql_query):
            logger.warning("Rejected unsafe SQL query: %s", sql_query[:200])
            return []

        try:
            rows = self._execute(sql_query, patient_ref_code)
        except Exception as exc:
            logger.warning("SQL execution failed: %s", exc)
            return []

        return self._rows_to_candidates(rows, sql_query)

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
    ) -> list[RetrievalCandidate]:
        candidates: list[RetrievalCandidate] = []
        for idx, row in enumerate(rows):
            ref = (
                row.get("chunk_ref_code")
                or row.get("examination_ref_code")
                or row.get("test_item_ref_code")
                or row.get("drug_item_ref_code")
                or f"sql_row_{idx}"
            )
            text = self._row_to_text(row)
            candidates.append(
                RetrievalCandidate(
                    chunk_ref_code=str(ref),
                    text=text,
                    score=1.0 - (idx * 0.01),  # mild ordering penalty
                    source="sql",
                    metadata={"row": row, "sql_query": sql_query},
                )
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