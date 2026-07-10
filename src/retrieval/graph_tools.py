"""Graph retriever: executes free-form Cypher against Neo4j on behalf of the agent."""
from __future__ import annotations

import logging
from typing import Any

from config.clients import Neo4jClient

logger = logging.getLogger(__name__)

_GENERIC_FALLBACK_CYPHER: str = """
    MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)
    RETURN e.examination_ref_code AS examination_ref_code,
           e.date AS date
    ORDER BY e.date DESC
    LIMIT $limit
"""


class GraphRetriever:
    """Executes free-form Cypher queries against the patient graph.

    Accepts a ``graph_query`` from the agent, executes it against Neo4j,
    and returns structured evidence records.  When no query is supplied, or
    when execution fails, a generic fallback Cypher returns the patient's
    examination timeline.
    """

    def __init__(self, neo4j: Neo4jClient, *, default_limit: int = 20):
        self.neo4j = neo4j
        self.default_limit = default_limit

    def retrieve(
        self,
        graph_query: str,
        patient_ref_code: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Execute ``graph_query`` (free-form Cypher) against Neo4j.

        Parameters
        ----------
        graph_query:
            Free-form Cypher query.  If blank/empty the generic fallback
            pattern is used instead.
        patient_ref_code:
            Patient scope — required.  Returns empty list when blank.
        limit:
            Maximum result rows (default 20).  Bound as ``$limit``.

        Returns
        -------
        list[dict[str, Any]]:
            Evidence records with ``text``, ``score``, ``source``, and
            ``intent`` fields.
        """
        if not patient_ref_code:
            logger.warning("Graph retrieval requested without a patient_ref_code.")
            return []

        effective_query = graph_query.strip() if graph_query else ""
        using_fallback = not bool(effective_query)
        if not effective_query:
            logger.info("Empty graph_query — using generic fallback.")
            effective_query = _GENERIC_FALLBACK_CYPHER

        params: dict[str, Any] = {
            "patient_ref_code": patient_ref_code,
            "limit": limit,
        }

        try:
            records = self.neo4j.execute_query(effective_query, params)
        except Exception as exc:
            logger.warning(
                "Graph query execution failed (%s); falling back to generic fallback.",
                exc,
            )
            effective_query = _GENERIC_FALLBACK_CYPHER
            records = self.neo4j.execute_query(effective_query, params)
            using_fallback = True

        intent = "general" if using_fallback else "graph_query"
        return self._records_to_evidence(records, intent)

    def _records_to_evidence(
        self,
        records: list[dict[str, Any]],
        intent: str,
    ) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        for record in records:
            evidence.append(
                {
                    **record,
                    "text": self._record_to_text(record),
                    "score": 0.5,
                    "source": "patient_graph",
                    "intent": intent,
                }
            )
        return evidence

    @staticmethod
    def _record_to_text(record: dict[str, Any]) -> str:
        parts: list[str] = []
        for key, value in record.items():
            if value is None or value == "":
                continue
            parts.append(f"{key}: {value}")
        return "; ".join(parts) if parts else "(empty graph record)"