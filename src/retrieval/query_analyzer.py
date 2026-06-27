"""SLM-based query analysis producing structured retrieval plans."""
from __future__ import annotations

import logging
import re

from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.models import QueryAnalysis, RetrievalPlan

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a clinical query analysis assistant for a Vietnamese healthcare Graph RAG system.
Analyze the user's query and return a structured retrieval plan.

Rules:
- intent_classification must be one of: general, lab_review, medication, diagnosis, timeline.
- Set retrieval_plan.sql=true when the query asks for structured/tabular data (labs, drugs, exams).
- Set retrieval_plan.vector=true when semantic matching of clinical text is needed.
- Set retrieval_plan.graph=true when patient timeline, medication history, diagnoses, or lab trends are needed.
- sql_query MUST be a read-only SELECT statement. Never INSERT/UPDATE/DELETE/DROP. Always filter by patient_ref_code.
- vector_query should be the rewritten_query or hyde_document text best suited for embedding search.
- graph_params provides parameters for predefined Cypher patterns (e.g. {"limit": 10}).
- Match the language of the user's query (Vietnamese or English)."""


class QueryAnalyzer:
    """SLM that analyzes a user query and returns a structured QueryAnalysis."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def analyze(self, query: str, patient_ref_code: str | None = None) -> QueryAnalysis:
        """Send query to SLM, get structured QueryAnalysis output."""
        fast = self._fast_path(query, patient_ref_code)
        if fast is not None:
            return fast

        user_prompt = (
            f"Patient ref code (may be null): {patient_ref_code}\n"
            f"User query: {query}"
        )
        try:
            structured_llm = self.llm.with_structured_output(QueryAnalysis)
            analysis = structured_llm.invoke([SystemMessage(_SYSTEM_PROMPT), HumanMessage(user_prompt)])
            # Ensure patient_scope is set if provided dynamically
            if not analysis.patient_scope and patient_ref_code:
                analysis.patient_scope = patient_ref_code
            return analysis
        except Exception as exc:
            logger.warning("Query analysis structured LLM call failed, using fallback: %s", exc)
            return self._fallback(query, patient_ref_code)

    def _fast_path(self, query: str, patient_ref_code: str | None) -> QueryAnalysis | None:
        """Deterministic fast-path that skips the LLM for trivially simple queries."""
        stripped = query.strip()
        if not stripped:
            return None

        # ── 1. Pure patient ref code ──────────────────────────────────────
        if re.match(r"^(DR|BN)\d+$", stripped):
            logger.info("Query analysis fast-path hit: pure patient ref code '%s'", stripped)
            ref = patient_ref_code or stripped
            return QueryAnalysis(
                user_intent=stripped,
                patient_scope=ref,
                need_rewrite=False,
                rewritten_query=stripped,
                need_hyde=False,
                hyde_document="",
                retrieval_plan=RetrievalPlan(sql=False, vector=True, graph=True),
                intent_classification="general",
                confidence=0.6,
                sql_query="",
                vector_query=stripped,
                graph_params={"patient_ref_code": ref},
            )

        # ── 2. Short query (≤2 words, no clinical intent, no Vietnamese) ───
        words = stripped.split()
        if len(words) <= 2:
            if not stripped.isascii():
                return None
            lowered = stripped.lower()
            has_keyword = any(
                t in lowered
                for t in (
                    "lab", "xét nghiệm", "labo",
                    "medication", "drug", "thuốc", "đơn thuốc",
                    "diagnos", "chẩn đoán", "bệnh",
                    "timeline", "dòng thời gian", "lịch sử", "history",
                )
            )
            if has_keyword:
                return None

            logger.info("Query analysis fast-path hit: short query '%s'", stripped)
            return QueryAnalysis(
                user_intent=stripped,
                patient_scope=patient_ref_code,
                need_rewrite=False,
                rewritten_query=stripped,
                need_hyde=False,
                hyde_document="",
                retrieval_plan=RetrievalPlan(sql=True, vector=True, graph=True),
                intent_classification="general",
                confidence=0.6,
                sql_query="",
                vector_query=stripped,
                graph_params={},
            )

        return None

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

        return QueryAnalysis(
            user_intent=query,
            patient_scope=patient_ref_code,
            need_rewrite=False,
            rewritten_query=query,
            need_hyde=False,
            hyde_document="",
            retrieval_plan=RetrievalPlan(sql=True, vector=True, graph=True),
            intent_classification=intent,
            confidence=0.3,
            sql_query="",
            vector_query=query,
            graph_params={},
        )
