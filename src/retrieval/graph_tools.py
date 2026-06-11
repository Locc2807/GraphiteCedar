"""Graph retriever: predefined Cypher patterns (no free-form Cypher from the agent)."""
from __future__ import annotations

import logging
from typing import Any

from config.clients import Neo4jClient
from config.models import GraphEvidence, QueryAnalysis

logger = logging.getLogger(__name__)

# ============================================================================
# Predefined Cypher patterns keyed by intent_classification.
# Parameters are bound via $placeholders; never string-interpolated.
# ============================================================================

_GRAPH_PATTERNS: dict[str, str] = {
    "lab_review": """
        MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)-[:HAS_LAB_PANEL]->(lp:LabPanel)-[:HAS_RESULT]->(lr:LabResult)
        WHERE lr.abnormal_flag = true
        RETURN e.examination_ref_code AS examination_ref_code,
               e.date AS date,
               lr.canonical_name AS lab_name,
               lr.abnormal_flag AS abnormal
        ORDER BY e.date DESC
        LIMIT $limit
    """,
    "medication": """
        MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)-[:HAS_PRESCRIPTION]->(rx:Prescription)-[:HAS_MEDICATION]->(m:Medication)
        RETURN e.examination_ref_code AS examination_ref_code,
               e.date AS date,
               m.canonical_drug_name AS drug_name
        ORDER BY e.date DESC
        LIMIT $limit
    """,
    "diagnosis": """
        MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)
        OPTIONAL MATCH (e)-[:HAS_LAB_PANEL]->(lp:LabPanel)-[:HAS_RESULT]->(lr:LabResult)
        WHERE lr.abnormal_flag = true
        OPTIONAL MATCH (e)-[:HAS_PRESCRIPTION]->(rx:Prescription)-[:HAS_MEDICATION]->(m:Medication)
        RETURN e.examination_ref_code AS examination_ref_code,
               e.date AS date,
               COLLECT(DISTINCT lr.canonical_name) AS abnormal_labs,
               COLLECT(DISTINCT m.canonical_drug_name) AS medications
        ORDER BY e.date DESC
        LIMIT $limit
    """,
    "timeline": """
        MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)
        RETURN e.examination_ref_code AS examination_ref_code,
               e.date AS date
        ORDER BY e.date ASC
        LIMIT $limit
    """,
    "general": """
        MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination)
        RETURN e.examination_ref_code AS examination_ref_code,
               e.date AS date
        ORDER BY e.date DESC
        LIMIT $limit
    """,
}


class GraphRetriever:
    """Executes predefined Cypher patterns against the patient graph.

    The agent must NOT generate free-form Cypher; it only selects one of the
    predefined patterns based on the SLM's intent_classification.
    """

    def __init__(self, neo4j: Neo4jClient, *, default_limit: int = 20):
        self.neo4j = neo4j
        self.default_limit = default_limit

    def retrieve(
        self,
        analysis: QueryAnalysis,
        patient_ref_code: str | None,
    ) -> list[GraphEvidence]:
        """If retrieval_plan.graph is False, return []. Otherwise execute the
        predefined Cypher pattern matching the intent classification."""
        if not analysis.retrieval_plan.graph:
            return []
        if not patient_ref_code:
            logger.warning("Graph retrieval requested without a patient_ref_code.")
            return []

        intent = analysis.intent_classification or "general"
        pattern = _GRAPH_PATTERNS.get(intent) or _GRAPH_PATTERNS["general"]

        params: dict[str, Any] = {"patient_ref_code": patient_ref_code}
        graph_params = getattr(analysis, "graph_params", {}) or {}
        limit = graph_params.get("limit", self.default_limit)
        try:
            params["limit"] = int(limit)
        except (TypeError, ValueError):
            params["limit"] = self.default_limit

        try:
            records = self.neo4j.execute_query(pattern, params)
        except Exception as exc:
            logger.warning("Graph retrieval failed for intent=%s: %s", intent, exc)
            return []

        return self._records_to_evidence(records, intent)

    def _records_to_evidence(
        self,
        records: list[dict[str, Any]],
        intent: str,
    ) -> list[GraphEvidence]:
        evidence: list[GraphEvidence] = []
        for record in records:
            exam_ref = record.get("examination_ref_code")
            text = self._record_to_text(record)
            evidence.append(
                GraphEvidence(
                    source="patient_graph",
                    examination_ref_code=exam_ref,
                    text=text,
                    data={**record, "intent": intent},
                )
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