"""SLM-based query analysis producing structured retrieval plans."""
from __future__ import annotations

import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.models import QueryAnalysis, RetrievalPlan

logger = logging.getLogger(__name__)
_SYSTEM_PROMPT = """Bạn là trợ lý phân tích truy vấn lâm sàng cho hệ thống hỗ trợ y tế tiếng Việt.
Phân tích truy vấn người dùng và trả về kế hoạch truy xuất có cấu trúc.

=== Phân loại ý định (intent_classification) ===
- lab_explanation: Giải thích kết quả xét nghiệm, chỉ số lab, xu hướng xét nghiệm của bệnh nhân.
- medication_guidance: Hướng dẫn dùng thuốc, tương tác thuốc, đơn thuốc của bệnh nhân, chống chỉ định.
- disease_education: Giáo dục bệnh lý, chẩn đoán, bệnh nền, nguyên nhân, triệu chứng, hướng điều trị.
- clinical_timeline: Dòng thời gian lâm sàng, lịch sử khám bệnh, diễn tiến theo thời gian.
- imaging_interpretation: Giải thích kết quả hình ảnh y khoa, MRI, X-quang, siêu âm, CT.
- general_advice: Lời khuyên y tế chung, phòng ngừa, lối sống, dinh dưỡng, sức khỏe tổng quát.
- general: Câu hỏi ngoài phạm vi lâm sàng hoặc mơ hồ, không phân loại được.

=== Quy tắc chung ===
- retrieval_plan.sql=true nếu truy vấn cần dạng bảng/xét nghiệm/thuốc/khám.
- retrieval_plan.graph=true nếu cần dòng thời gian, tiền sử thuốc, chẩn đoán, quan hệ kiến thức y khoa.
- KHÔNG dùng luật quyết định để bật/tắt việc sinh rewritten_query hay hyde_document — luôn sinh đầy đủ cả hai như hướng dẫn trong Quy tắc xuất câu truy vấn.
- vector_query: text tốt nhất cho tìm kiếm embedding.
- sql_query PHẢI là SELECT, CHỈ đọc. Không INSERT/UPDATE/DELETE/DROP.
- Lọc bệnh nhân: examinations.patient_ref_code là cột neo. Các bảng con (lab_panels, lab_items, prescriptions, drug_items, image_reports) KHÔNG có patient_ref_code — JOIN qua examinations để lọc.

=== Quy tắc xuất câu truy vấn (BẮT BUỘC) ===
- LUÔN tạo rewritten_query: viết lại truy vấn người dùng rõ ràng hơn và tối ưu cho tìm kiếm vector. Ngay cả khi truy vấn đã rõ, vẫn viết lại.
- LUÔN tạo hyde_document: đoạn văn giả lập bệnh án chứa câu trả lời giả định cho truy vấn. Dù truy vấn đơn giản hay phức tạp.
- retrieval_plan.sql=false ⇒ sql_query="" (BỎ TRỐNG tuyệt đối). KHÔNG bao giờ sinh sql_query khi không cần SQL.
- retrieval_plan.graph=false ⇒ graph_query="" (BỎ TRỐNG tuyệt đối). KHÔNG bao giờ sinh graph_query khi không cần đồ thị.
- Sau khi sinh, KIỂM TRA lại: nếu retrieval_plan.sql=false mà sql_query không rỗng ⇒ xóa. Tương tự với graph.

=== Quy tắc phạm vi bệnh nhân (patient_scope) ===
- patient_scope LÀ TÙY CHỌN. Nếu được cung cấp mã bệnh nhân trong ngữ cảnh đầu vào, đặt patient_scope bằng mã đó (hệ thống sẽ tự động điền nếu SLM bỏ qua).
- Nếu truy vấn y tế chung, câu hỏi lý thuyết hoặc giáo dục bệnh lý không liên quan đến bệnh nhân cụ thể (ví dụ: "Viêm gan B là gì?", "Tác dụng phụ của Aspirin là gì?"), đặt patient_scope="" (chuỗi rỗng) hoặc null. KHÔNG cố gắng gắn mã bệnh nhân vào các câu hỏi dạng này.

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
(Drug)-[:INTERACTS_WITH]->(Drug)
(Guideline)-[:RECOMMENDS]->(Drug)
(Guideline)-[:RECOMMENDS]->(Disease)
(Drug)-[:IS_A]->(Drug)
(Disease)-[:IS_A]->(Disease)
(Symptom)-[:IS_A]->(Symptom)
(Medication)-[:IS_DRUG]->(Drug)
(LabResult)-[:IS_MARKER]->(LabMarker)

=== Quy tắc sinh Cypher (graph_query) ===
- graph_query là CÂU LỆNH CYPHER TỰ DO (free-form), do SLM sinh ra dựa trên ý định truy vấn.
- Dùng chính xác labels và relationships đã liệt kê ở trên. KHÔNG dùng label/relationship không tồn tại.
- Lọc bệnh nhân BẮT BUỘC qua pattern: (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination).
- Truyền tham số bằng cú pháp Cypher: $patient_ref_code (mã bệnh nhân)
- KHÔNG hardcode giá trị bệnh nhân — luôn dùng tham số $patient_ref_code.
- Nếu truy vấn không cần đồ thị (retrieval_plan.graph=false), để graph_query="".

Mẫu Cypher:
- Dòng thời gian: MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e:Examination) RETURN e ORDER BY e.date_of_examination DESC
- Thuốc: MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e)-[:HAS_PRESCRIPTION]->(pr)-[:HAS_MEDICATION]->(m:Medication) RETURN m.canonical_drug_name, m.uses, e.date_of_examination ORDER BY e.date_of_examination DESC
- Xu hướng xét nghiệm: MATCH (p:Patient {patient_ref_code: $patient_ref_code})-[:HAS_EXAMINATION]->(e)-[:HAS_LAB_PANEL]->(lp)-[:HAS_RESULT]->(lr:LabResult {canonical_name: $marker}) RETURN lr.result, lr.unit, e.date_of_examination ORDER BY e.date_of_examination DESC
- Tương tác thuốc: MATCH (d:Drug)-[:INTERACTS_WITH]->(d2:Drug) WHERE d.name=$drug_name RETURN d2.name, d2.canonical_drug_name

=== Quy tắc vector_filter ===
- vector_filter là dict JSON lọc payload trong Qdrant collection clinical_chunks.
- Các khóa phổ biến: {"chunk_type": "<loại>", "date": "<ISO>"}
- chunk_type nhận một trong các giá trị: lab_item, drug_item, image_report, exam_note, exam_diagnosis, exam_medical_history, exam_pathological, exam_summary, exam_note_other, drug_uses, general.
- date là chuỗi ISO YYYY-MM-DD (ví dụ: "2024-01-15").
- Nếu không cần lọc vector, để vector_filter={}.
"""

_DATA_INTENTS = {
    "lab_explanation",
    "medication_guidance",
    "clinical_timeline",
    "imaging_interpretation",
}

_GENERATE_SQL_PROMPT = """Bạn là chuyên gia PostgreSQL cho hệ thống y tế tiếng Việt.
Nhiệm vụ: sinh ĐÚNG MỘT câu lệnh SELECT để lấy dữ liệu trả lời truy vấn của bệnh nhân.
CHỈ trả về câu SQL thuần, KHÔNG giải thích, KHÔNG bọc trong markdown hay dấu ```.
CHỈ dùng SELECT. Tuyệt đối KHÔNG INSERT/UPDATE/DELETE/DROP/ALTER.

Schema (chỉ dùng các bảng và cột này):
patients(patient_ref_code, tenant_id, last_seen_at, updated_at)
examinations(examination_ref_code, patient_ref_code, date_of_examination, medical_history, pathological, diagnose, summary, note, blood_pressure_systolic, blood_pressure_diastolic, heart_rate, temperature, breathing_rate, weight, height, bmi)
lab_panels(test_ref_code, examination_ref_code, action_name)
lab_items(test_item_ref_code, test_ref_code, examination_ref_code, date_of_examination, action_name, canonical_name, result, unit, normal_value)
prescriptions(drug_ref_code, examination_ref_code, notes)
drug_items(drug_item_ref_code, drug_ref_code, examination_ref_code, canonical_drug_name, quantity, uses)
image_reports(image_analyse_ref_code, examination_ref_code, action_name, summary)

Quy tắc:
- examinations.patient_ref_code là cột neo DUY NHẤT để lọc bệnh nhân.
- lab_panels/lab_items/prescriptions/drug_items/image_reports KHÔNG có patient_ref_code -> JOIN qua examinations.examination_ref_code rồi WHERE e.patient_ref_code = '<code>'.
- Tên chỉ số xét nghiệm: dùng lab_items.canonical_name, khớp gần đúng bằng ILIKE '%ten%' (ví dụ ALT, AST, GGT).
- Tên thuốc: dùng drug_items.canonical_drug_name, khớp gần đúng bằng ILIKE.
- Nếu có thể trả nhiều dòng, thêm LIMIT 500.
- Khi liên quan thời gian, sắp xếp theo date_of_examination DESC.
"""

def _message_text(resp) -> str:
    content = getattr(resp, "content", resp)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                parts.append(blk.get("text", "") or "")
        return "".join(parts)
    return str(content)

def _parse_query_analysis(text):
    if not text:
        return None
    t = text.strip()
    if "```" in t:
        chunks = [c for c in t.split("```") if "{" in c]
        if chunks:
            t = max(chunks, key=len)
    t = t.strip()
    if t[:4].lower() == "json":
        t = t[4:].lstrip()
    start = t.find("{")
    end = t.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    frag = t[start:end + 1]
    try:
        return QueryAnalysis.model_validate_json(frag)
    except Exception:
        pass
    try:
        return QueryAnalysis.model_validate(json.loads(frag))
    except Exception:
        return None

def _clean_sql(text) -> str:
    if not text:
        return ""
    t = text.strip()
    if "```" in t:
        chunks = [c for c in t.split("```") if "select" in c.lower()]
        if chunks:
            t = max(chunks, key=len)
    t = t.strip()
    if t[:3].lower() == "sql":
        t = t[3:].lstrip(" \n:")
    if ";" in t:
        t = t.split(";")[0]
    t = t.strip()
    low = t.lower()
    pos = low.find("select")
    if pos == -1:
        return ""
    return t[pos:].strip()

def _analysis_json_schema() -> dict:
    """JSON schema for QueryAnalysis: MỌI field đều required + enum cho intent.

    Constrained decoding của Ollama bỏ qua các property optional, khiến model
    âm thầm bỏ `intent_classification`/`retrieval_plan` và rơi về default
    (intent=general, sql=false). Ép required buộc model chọn rõ ràng để _repair
    can thiệp được.
    """
    schema = QueryAnalysis.model_json_schema()

    def _force_required(node):
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict) and props:
                node["required"] = list(props.keys())
                for sub in props.values():
                    _force_required(sub)
            if isinstance(node.get("items"), dict):
                _force_required(node["items"])
        elif isinstance(node, list):
            for item in node:
                _force_required(item)

    _force_required(schema)
    for sub in schema.get("$defs", {}).values():
        _force_required(sub)

    props = schema.get("properties", {})
    if "intent_classification" in props:
        props["intent_classification"]["enum"] = [
            "lab_explanation",
            "medication_guidance",
            "disease_education",
            "clinical_timeline",
            "imaging_interpretation",
            "general_advice",
            "general",
        ]
    return schema

class QueryAnalyzer:
    """SLM that analyzes a user query and returns a structured QueryAnalysis."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def analyze(self, query: str, patient_ref_code: str | None = None) -> QueryAnalysis:
        """Send query to SLM, get structured QueryAnalysis output."""
        user_prompt = (
            f"Patient ref code (may be null): {patient_ref_code}\nUser query: {query}"
        )
        messages = [SystemMessage(_SYSTEM_PROMPT), HumanMessage(user_prompt)]
        try:
            analysis = self._invoke_structured(messages)
            if analysis is None:
                logger.warning("Structured parse failed; using fallback")
                return self._fallback(query, patient_ref_code)
            if not analysis.patient_scope and patient_ref_code:
                analysis.patient_scope = patient_ref_code
            return self._repair(analysis, query, patient_ref_code)
        except Exception as exc:
            logger.warning("Query analysis failed, using fallback: %s", exc)
            return self._fallback(query, patient_ref_code)

    def _invoke_structured(self, messages):
        # 1) Ollama constrained decoding: JSON schema qua `format`
        try:
            resp = self.llm.bind(format=_analysis_json_schema()).invoke(messages)
            parsed = _parse_query_analysis(_message_text(resp))
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("Constrained JSON-schema decode failed: %s", exc)
        # 2) OpenAI-compatible JSON mode
        try:
            resp = self.llm.bind(response_format={"type": "json_object"}).invoke(messages)
            parsed = _parse_query_analysis(_message_text(resp))
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("JSON object mode failed: %s", exc)
        # 3) Native structured output
        try:
            structured_llm = self.llm.with_structured_output(QueryAnalysis)
            raw = structured_llm.invoke(messages)
            return QueryAnalysis.model_validate(raw)
        except Exception as exc:
            logger.warning("with_structured_output failed: %s", exc)
        return None

    def _repair(self, analysis, query, patient_ref_code):
        plan = analysis.retrieval_plan or RetrievalPlan()
        if analysis.intent_classification in _DATA_INTENTS:
            plan.sql = True
        if not analysis.rewritten_query:
            analysis.rewritten_query = query
        if not analysis.vector_query:
            analysis.vector_query = analysis.rewritten_query or query
        if not plan.sql:
            analysis.sql_query = ""
        elif not (analysis.sql_query or "").strip():
            analysis.sql_query = self._generate_sql(query, patient_ref_code)
        if not plan.graph:
            analysis.graph_query = ""
        analysis.retrieval_plan = plan
        return analysis

    def _generate_sql(self, query: str, patient_ref_code: str | None) -> str:
        user_prompt = (
            f"patient_ref_code = {patient_ref_code or 'NULL'}\n"
            f"Truy vấn: {query}\n"
            f"Trả về DUY NHẤT một câu lệnh SQL SELECT."
        )
        try:
            resp = self.llm.invoke(
                [SystemMessage(_GENERATE_SQL_PROMPT), HumanMessage(user_prompt)]
            )
            return _clean_sql(_message_text(resp))
        except Exception as exc:
            logger.warning("Secondary SQL generation failed: %s", exc)
            return ""

    def _fallback(self, query: str, patient_ref_code: str | None) -> QueryAnalysis:
        """Deterministic fallback when the SLM is unavailable."""
        return QueryAnalysis(
            rewritten_query=query,
            hyde_document="",
            intent_classification="general",
            patient_scope=patient_ref_code,
            vector_query=query,
            retrieval_plan=RetrievalPlan(sql=True, graph=True),
        )
