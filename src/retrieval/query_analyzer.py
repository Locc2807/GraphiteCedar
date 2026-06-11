"""SLM-based query analysis producing structured retrieval plans."""
from __future__ import annotations

import logging
from typing import Any

from config.clients import LLMClient
from config.models import QueryAnalysis, RetrievalPlan

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a clinical query analysis assistant for a Vietnamese healthcare Graph RAG system.
Analyze the user's query and return STRICT JSON only (no markdown, no prose) with these exact fields:

{
  "user_intent": "<one sentence describing what the user wants to know>",
  "patient_scope": "<patient ref code if explicitly mentioned, else null>",
  "need_rewrite": <bool>,
  "rewritten_query": "<optimized retrieval query, empty string if no rewrite needed>",
  "need_hyde": <bool>,
  "hyde_document": "<hypothetical clinical document paragraph that would answer the query, empty if not needed>",
  "retrieval_plan": {"sql": <bool>, "vector": <bool>, "graph": <bool>},
  "intent_classification": "<one of: general, lab_review, medication, diagnosis, timeline>",
  "confidence": <float 0..1>,
  "sql_query": "<safe SELECT SQL for PostgreSQL if retrieval_plan.sql is true, else empty>",
  "vector_query": "<search text for vector retrieval if retrieval_plan.vector is true, else empty>",
  "graph_params": {"<param_name>": "<value>"} 
}

Rules:
- intent_classification must be one of: general, lab_review, medication, diagnosis, timeline.
- Set retrieval_plan.sql=true when the query asks for structured/tabular data (labs, drugs, exams).
- Set retrieval_plan.vector=true when semantic matching of clinical text is needed.
- Set retrieval_plan.graph=true when patient timeline, medication history, diagnoses, or lab trends are needed.
- sql_query MUST be a read-only SELECT statement. Never INSERT/UPDATE/DELETE/DROP. Always filter by patient_ref_code.
- vector_query should be the rewritten_query or hyde_document text best suited for embedding search.
- graph_params provides parameters for predefined Cypher patterns (e.g. {"limit": 10}).
- Match the language of the user's query (Vietnamese or English).
- Output JSON only."""


class QueryAnalyzer:
    """SLM that analyzes a user query and returns a structured QueryAnalysis."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def analyze(self, query: str, patient_ref_code: str | None = None) -> QueryAnalysis:
        """Send query to SLM, get structured QueryAnalysis output."""
        user_prompt = (
            f"Patient ref code (may be null): {patient_ref_code}\n"
            f"User query: {query}\n\n"
            "Return the JSON analysis now."
        )
        try:
            data: dict[str, Any] = self.llm.complete_json(_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:
            logger.warning("Query analysis LLM call failed, using fallback: %s", exc)
            return self._fallback(query, patient_ref_code)

        return self._parse_analysis(data, query, patient_ref_code)

    def _parse_analysis(
        self,
        data: dict[str, Any],
        query: str,
        patient_ref_code: str | None,
    ) -> QueryAnalysis:
        plan_data = data.get("retrieval_plan", {}) or {}
        retrieval_plan = RetrievalPlan(
            sql=bool(plan_data.get("sql", False)),
            vector=bool(plan_data.get("vector", False)),
            graph=bool(plan_data.get("graph", False)),
        )
        analysis = QueryAnalysis(
            user_intent=data.get("user_intent", query),
            patient_scope=data.get("patient_scope") or patient_ref_code,
            need_rewrite=bool(data.get("need_rewrite", False)),
            rewritten_query=data.get("rewritten_query", "") or "",
            need_hyde=bool(data.get("need_hyde", False)),
            hyde_document=data.get("hyde_document", "") or "",
            retrieval_plan=retrieval_plan,
            intent_classification=data.get("intent_classification", "general") or "general",
            confidence=float(data.get("confidence", 0.5)),
        )
        # Attach extra SLM-generated fields via __dict__ (dataclass allows attribute setting
        # because QueryAnalysis is not frozen).
        analysis.sql_query = data.get("sql_query", "") or ""  # type: ignore[attr-defined]
        analysis.vector_query = data.get("vector_query", "") or ""  # type: ignore[attr-defined]
        analysis.graph_params = data.get("graph_params", {}) or {}  # type: ignore[attr-defined]
        return analysis

    def _fallback(self, query: str, patient_ref_code: str | None) -> QueryAnalysis:
        """Deterministic fallback when the SLM is unavailable."""
        lowered = query.lower()
        intent = "general"
        if any(t in lowered for t in ("lab", "xét nghiệm", "labo")):
            intent = "lab_review"
        elif any(t in lowered for t in ("medication", "drug", "thuốc", "đơn thuốc")):
            intent = "medication"
        elif any(t in lowered for t in ("diagnos", "chẩn đoán", "bệnh")):
            intent = "diagnosis"
        elif any(t in lowered for t in ("timeline", "dòng thời gian", "lịch sử", "history")):
            intent = "timeline"

        plan = RetrievalPlan(sql=True, vector=True, graph=True)
        analysis = QueryAnalysis(
            user_intent=query,
            patient_scope=patient_ref_code,
            need_rewrite=False,
            rewritten_query=query,
            need_hyde=False,
            hyde_document="",
            retrieval_plan=plan,
            intent_classification=intent,
            confidence=0.3,
        )
        analysis.sql_query = ""  # type: ignore[attr-defined]
        analysis.vector_query = query  # type: ignore[attr-defined]
        analysis.graph_params = {}  # type: ignore[attr-defined]
        return analysis