"""Graph retriever: executes free-form Cypher against Neo4j on behalf of the agent."""
from __future__ import annotations

import logging
import re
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


# Whole-word Cypher keywords that write, change schema/permissions, run
# procedures or switch database. None may appear in SLM-generated Cypher.
_FORBIDDEN_WORDS = {
    "create", "merge", "delete", "detach", "set", "remove", "drop",
    "foreach", "load", "call", "yield", "use", "show", "terminate",
    "grant", "deny", "revoke", "alter", "rename", "constraint", "index",
}
_ALLOWED_FIRST_WORDS = {"match", "optional", "with", "unwind", "return"}

# Labels holding per-patient data: a query touching them (or any
# unlabelled / unknown label) must be bound to $patient_ref_code.
_KNOWLEDGE_LABELS = {"drug", "disease", "symptom", "labmarker", "guideline"}
_KNOWLEDGE_RELS = {
    "treats", "contraindicated_for", "causes", "has_lab_marker",
    "interacts_with", "recommends", "is_a",
}

_STRING_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_WORD_RE = re.compile(r"[a-z_][a-z0-9_]*")
_TAG_RE = re.compile(r":\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*\|\s*:?\s*[A-Za-z_][A-Za-z0-9_]*)*)")
_UNTYPED_REL_RE = re.compile(r"\[[^\]:]*\]|--")
_LITERAL_PATIENT_RE = re.compile(r"patient_ref_code\s*(?::|=)\s*(?:\'|\")", re.IGNORECASE)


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

        if not using_fallback and not self._is_safe_cypher(effective_query):
            logger.warning(
                "Rejected unsafe Cypher (%s); using generic fallback.",
                effective_query[:200],
            )
            effective_query = _GENERIC_FALLBACK_CYPHER
            using_fallback = True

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

    @staticmethod
    def _is_safe_cypher(cypher: str) -> bool:
        """True only for a single, read-only, patient-scoped Cypher query.

        Defence in depth on top of the READ-mode transaction in
        ``Neo4jClient.execute_query``. Rules:

        * one statement, no comments or backtick-quoted identifiers;
        * no write / schema / procedure / USE / SHOW keywords;
        * if it references ``$patient_ref_code`` it must not also hard-code a
          patient code literal;
        * if it does not, it may only touch knowledge-graph labels and
          knowledge relationship types (never patient data).
        """
        text = cypher.strip().rstrip(";").strip()
        if not text or any(tok in text for tok in (";", "//", "/*", "`")):
            return False

        bare = _STRING_RE.sub("''", text)
        if "'" in bare.replace("''", "") or '"' in bare:
            return False  # unbalanced quote
        lowered = bare.lower()
        words = _WORD_RE.findall(lowered)
        if not words or words[0] not in _ALLOWED_FIRST_WORDS:
            return False
        if set(words) & _FORBIDDEN_WORDS:
            return False
        if any(w.startswith(("apoc", "dbms", "db_")) for w in words):
            return False

        if "$patient_ref_code" in lowered:
            return not _LITERAL_PATIENT_RE.search(bare)

        # Not bound to a patient: knowledge graph only.
        tags: set[str] = set()
        for group in _TAG_RE.findall(lowered):
            tags.update(t.strip(" :") for t in group.split("|"))
        if not tags or not tags <= (_KNOWLEDGE_LABELS | _KNOWLEDGE_RELS):
            return False
        return not _UNTYPED_REL_RE.search(lowered)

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