"""SLM-based query analysis producing structured retrieval plans."""
from __future__ import annotations

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.models import QueryAnalysis, RetrievalPlan

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """Bạn là trợ lý phân tích truy vấn lâm sàng cho hệ thống Graph RAG y tế tiếng Việt.
Phân tích truy vấn người dùng và trả về kế hoạch truy xuất có cấu trúc.

=== Quy tắc ===
- intent_classification phải là: general | lab_review | medication | diagnosis | timeline.
- retrieval_plan.sql=true nếu truy vấn cần dạng bảng/xét nghiệm/thuốc/khám.
- retrieval_plan.vector=true nếu cần so khớp ngữ nghĩa văn bản lâm sàng.
- retrieval_plan.graph=true nếu cần dòng thời gian, tiền sử thuốc, chẩn đoán, xu hướng xét nghiệm.
- need_rewrite=true khi truy vấn mơ hồ/thiếu thông tin → viết lại rõ ràng hơn. Nếu truy vấn đã rõ → need_rewrite=false.
- message = rewritten_query (nếu need_rewrite=true) hoặc nguyên bản truy vấn gốc. ĐÂY LÀ TEXT QUERY DOWNSTREAM SẼ DÙNG (SQL/vector/graph retriever).
- need_hyde=true khi cần suy luận lâm sàng phức tạp → tạo hyde_document (đoạn văn giả lập bệnh án). Truy vấn đơn giản → need_hyde=false.
- sql_query PHẢI là SELECT, CHỈ đọc. Không INSERT/UPDATE/DELETE/DROP.
- Lọc bệnh nhân: examinations.patient_ref_code là cột neo. Các bảng con (lab_panels, lab_items, prescriptions, drug_items, image_reports) KHÔNG có patient_ref_code — JOIN qua examinations để lọc.
- vector_query: text tốt nhất cho tìm kiếm embedding (dùng message hoặc hyde_document).
- graph_params: tham số cho Cypher patterns, ví dụ {"limit": 10}.
- Dùng ngôn ngữ phù hợp với truy vấn người dùng (tiếng Việt hoặc tiếng Anh).

=== Schema PostgreSQL (CHỈ dùng các tên bảng này) ===
patients(patient_ref_code TEXT PK, tenant_id TEXT, last_seen_at TIMESTAMP, updated_at TIMESTAMP)
examinations(
  examination_ref_code TEXT PK,
  patient_ref_code TEXT NOT NULL,   -- Cột neo DUY NHẤT để lọc bệnh nhân
  date_of_examination DATE,
  medical_history TEXT,             -- Ví dụ: "Viêm gan B"
  pathological TEXT,
  diagnose TEXT,                    -- Chẩn đoán chính, ví dụ: "Viêm gan virus B mạn tính"
  summary TEXT, note TEXT,
  blood_pressure_systolic INT,      -- Ví dụ: 135
  blood_pressure_diastolic INT,     -- Ví dụ: 63
  heart_rate TEXT, temperature TEXT,
  breathing_rate TEXT, weight TEXT, height TEXT, bmi TEXT
)
lab_panels(test_ref_code TEXT PK, examination_ref_code TEXT, action_name TEXT)
lab_items(
  test_item_ref_code TEXT PK, test_ref_code TEXT, examination_ref_code TEXT,
  date_of_examination DATE, action_name TEXT,
  canonical_name TEXT,              -- Tên chỉ số xét nghiệm, ví dụ: "ALT", "AST"
  result TEXT,                      -- Giá trị kết quả dạng text
  unit TEXT, normal_value TEXT
)
prescriptions(drug_ref_code TEXT PK, examination_ref_code TEXT, notes TEXT)
drug_items(
  drug_item_ref_code TEXT PK, drug_ref_code TEXT, examination_ref_code TEXT,
  canonical_drug_name TEXT,         -- Tên thuốc, ví dụ: "Boganic"
  quantity TEXT,                    -- Ví dụ: "20 viên"
  uses TEXT
)
image_reports(image_analyse_ref_code TEXT PK, examination_ref_code TEXT, action_name TEXT, summary TEXT)

=== Quy tắc SQL ===
- CHỈ dùng SELECT.
- CHỈ tham chiếu các bảng liệt kê ở trên.
- KHÔNG dùng bảng không tồn tại như Patient, Diagnosis, Vital, Medication (số ít), LabResult, ImagingReport.
- KHÔNG dùng cột không tồn tại như patient_ref_code trên bảng con, result_raw, result_num, quantity_raw, quantity_num.
- Để lọc theo bệnh nhân: JOIN bảng con qua examinations (ví dụ: JOIN examinations e ON li.examination_ref_code = e.examination_ref_code WHERE e.patient_ref_code = '<code>').
- Huyết áp: dùng examinations.blood_pressure_systolic / examinations.blood_pressure_diastolic.
- Chẩn đoán/tiền sử: dùng examinations.diagnose / examinations.medical_history.
- Tên thuốc: dùng drug_items.canonical_drug_name.
- Tên chỉ số xét nghiệm: dùng lab_items.canonical_name.

=== Schema đồ thị Neo4j ===
Nodes: Patient, Examination, ImagingReport, LabPanel, LabResult, Prescription, Medication, Drug, Disease, Symptom, LabMarker, Guideline

Relationships:
(Patient)-[:HAS_EXAMINATION]->(Examination)
(Examination)-[:HAS_IMAGING_REPORT]->(ImagingReport)
(Examination)-[:HAS_LAB_PANEL]->(LabPanel)
(LabPanel)-[:HAS_RESULT]->(LabResult)
(Examination)-[:HAS_PRESCRIPTION]->(Prescription)
(Prescription)-[:HAS_MEDICATION]->(Medication)
(Examination)-[:NEXT_EXAMINATION]->(Examination)
(Examination)-[:HAS_DIAGNOSIS]->(Disease)

Knowledge:
(Drug)-[:TREATS]->(Disease)
(Drug)-[:CONTRAINDICATED_FOR]->(Disease)
(Disease)-[:CAUSES]->(Symptom)
(Disease)-[:HAS_LAB_MARKER]->(LabMarker)

=== Mẫu Cypher ===
- Dòng thời gian: MATCH (p:Patient {patient_ref_code: $ref})-[:HAS_EXAMINATION]->(e:Examination) RETURN e ORDER BY e.date_of_examination DESC SKIP 0 LIMIT $limit
- Thuốc: MATCH (p:Patient {patient_ref_code: $ref})-[:HAS_EXAMINATION]->(e)-[:HAS_PRESCRIPTION]->(pr)-[:HAS_MEDICATION]->(m:Medication) RETURN m.canonical_drug_name, m.uses, e.date_of_examination ORDER BY e.date_of_examination DESC LIMIT $limit
- Xu hướng xét nghiệm: MATCH (p:Patient {patient_ref_code: $ref})-[:HAS_EXAMINATION]->(e)-[:HAS_LAB_PANEL]->(lp)-[:HAS_RESULT]->(lr:LabResult {canonical_name: $marker}) RETURN lr.result, lr.unit, e.date_of_examination ORDER BY e.date_of_examination DESC LIMIT $limit
- Chẩn đoán: MATCH (p:Patient {patient_ref_code: $ref})-[:HAS_EXAMINATION]->(e)-[:HAS_DIAGNOSIS]->(d:Disease) RETURN d.name, e.date_of_examination ORDER BY e.date_of_examination DESC LIMIT $limit"""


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
            raw = structured_llm.invoke([SystemMessage(_SYSTEM_PROMPT), HumanMessage(user_prompt)])
            # Some vLLM endpoints return dict instead of typed QueryAnalysis
            analysis = raw if isinstance(raw, QueryAnalysis) else QueryAnalysis(**raw)
            # Ensure patient_scope is set if provided dynamically
            if not analysis.patient_scope and patient_ref_code:
                analysis.patient_scope = patient_ref_code
            # Enforce: message = rewritten_query if need_rewrite else original input
            analysis.message = analysis.rewritten_query if analysis.need_rewrite else query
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
                message=stripped,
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
                message=stripped,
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
            message=query,
            need_hyde=False,
            hyde_document="",
            retrieval_plan=RetrievalPlan(sql=True, vector=True, graph=True),
            intent_classification=intent,
            confidence=0.3,
            sql_query="",
            vector_query=query,
            graph_params={},
        )
