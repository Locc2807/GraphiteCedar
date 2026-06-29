"""SLM-based query analysis producing structured retrieval plans."""
from __future__ import annotations

import logging
import re

from langchain_core.language_models import BaseChatModel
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
- sql_query MUST be a read-only SELECT statement. Never INSERT/UPDATE/DELETE/DROP.
- For patient filtering: examinations.patient_ref_code is the anchor. Child tables (lab_panels, lab_items, prescriptions, drug_items, image_reports) have NO patient_ref_code column — JOIN through examinations to filter by patient.
- vector_query should be the rewritten_query or hyde_document text best suited for embedding search.
- graph_params provides parameters for predefined Cypher patterns (e.g. {"limit": 10}).
- Match the language of the user's query (Vietnamese or English).

=== PostgreSQL schema (only these tables exist; use ONLY these names) ===
patients(patient_ref_code TEXT PK, tenant_id TEXT, last_seen_at TIMESTAMP, updated_at TIMESTAMP)
examinations(
  examination_ref_code TEXT PK,
  patient_ref_code TEXT NOT NULL,   -- ONLY anchor for patient filtering
  date_of_examination DATE,
  medical_history TEXT,             -- e.g. "Viêm gan B"
  pathological TEXT,
  diagnose TEXT,                    -- main diagnosis, e.g. "Viêm gan virus B mạn tính"
  summary TEXT, note TEXT,
  blood_pressure_systolic INT,      -- e.g. 135
  blood_pressure_diastolic INT,     -- e.g. 63
  heart_rate TEXT, temperature TEXT,
  breathing_rate TEXT, weight TEXT, height TEXT, bmi TEXT
)
lab_panels(test_ref_code TEXT PK, examination_ref_code TEXT, action_name TEXT)
lab_items(
  test_item_ref_code TEXT PK, test_ref_code TEXT, examination_ref_code TEXT,
  date_of_examination DATE, action_name TEXT,
  canonical_name TEXT,              -- lab marker, e.g. "ALT", "AST"
  result TEXT,                      -- result value as text
  unit TEXT, normal_value TEXT
)
prescriptions(drug_ref_code TEXT PK, examination_ref_code TEXT, notes TEXT)
drug_items(
  drug_item_ref_code TEXT PK, drug_ref_code TEXT, examination_ref_code TEXT,
  canonical_drug_name TEXT,         -- drug name, e.g. "Boganic"
  quantity TEXT,                    -- e.g. "20 viên"
  uses TEXT
)
image_reports(image_analyse_ref_code TEXT PK, examination_ref_code TEXT, action_name TEXT, summary TEXT)

=== Allowed SQL tokens ===
- ONLY use SELECT statements.
- ONLY reference tables listed above (examinations, lab_items, lab_panels, prescriptions, drug_items, image_reports, patients).
- NEVER reference non-existent tables like Patient, Diagnosis, Vital, Medication (singular), LabResult, ImagingReport.
- NEVER reference non-existent columns like patient_ref_code on child tables, result_raw, result_num, quantity_raw, quantity_num.
- To filter by patient: JOIN child tables through examinations (e.g. JOIN examinations e ON li.examination_ref_code = e.examination_ref_code WHERE e.patient_ref_code = '<code>').
- For blood pressure: use examinations.blood_pressure_systolic / examinations.blood_pressure_diastolic.
- For diagnosis/medical_history: use examinations.diagnose / examinations.medical_history.
- For drug names: use drug_items.canonical_drug_name.
- For lab marker names: use lab_items.canonical_name."""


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
