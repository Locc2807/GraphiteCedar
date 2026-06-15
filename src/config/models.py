"""Data models for the Clinical Graph RAG system."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field


# ============================================================================
# Abnormal Detection Result
# ============================================================================

@dataclass
class AbnormalResult:
    abnormal_flag: bool | None
    abnormal_direction: str | None
    abnormal_reason: str | None


# ============================================================================
# Parsed (raw JSON → Python objects)
# ============================================================================

@dataclass(frozen=True)
class ParsedExam:
    patient_ref_code: str
    examination_ref_code: str
    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class ParsedClinicalFile:
    filename: str
    raw_json: list[dict[str, Any]]
    examinations: list[ParsedExam]


# ============================================================================
# Normalized (parsed → typed fields with numeric conversion)
# ============================================================================

@dataclass
class NormalizedExam:
    patient_ref_code: str
    examination_ref_code: str
    date_of_examination: str | None
    blood_pressure_raw: str | None
    systolic: int | None
    diastolic: int | None
    heart_rate_raw: str | None
    heart_rate_num: float | None
    temperature_raw: str | None
    temperature_num: float | None
    breathing_rate_raw: str | None
    breathing_rate_num: float | None
    weight_raw: str | None
    weight_num: float | None
    height_raw: str | None
    height_num: float | None
    bmi_raw: str | None
    bmi_num: float | None
    raw_payload: dict[str, Any]


@dataclass
class ImageReport:
    image_analyse_ref_code: str
    examination_ref_code: str
    patient_ref_code: str
    date_of_examination: str | None
    action_code: str | None
    action_name: str | None
    request: str | None
    summary: str | None
    raw_payload: dict[str, Any]


@dataclass
class LabPanel:
    test_ref_code: str
    examination_ref_code: str
    patient_ref_code: str
    action_code: str | None
    action_name: str | None
    raw_payload: dict[str, Any]


@dataclass
class LabItem:
    test_item_ref_code: str
    test_ref_code: str
    examination_ref_code: str
    patient_ref_code: str
    date_of_examination: str | None
    action_code: str | None
    action_name: str | None
    canonical_name: str
    result_raw: str | None
    result_num: float | None
    unit: str | None
    normal_value_raw: str | None
    abnormal_flag: bool | None
    abnormal_direction: str | None
    abnormal_reason: str | None
    raw_payload: dict[str, Any]


@dataclass
class Prescription:
    drug_ref_code: str
    examination_ref_code: str
    patient_ref_code: str
    notes: str | None
    raw_payload: dict[str, Any]


@dataclass
class DrugItem:
    drug_item_ref_code: str
    drug_ref_code: str
    examination_ref_code: str
    patient_ref_code: str
    item_order: int | None
    unit_code: str | None
    unit_name: str | None
    supplies_code: str | None
    supplies_name: str | None
    canonical_drug_name: str
    quantity_raw: str | None
    quantity_num: float | None
    uses: str | None
    raw_payload: dict[str, Any]


@dataclass
class NormalizedClinicalBundle:
    patient_ref_code: str
    examinations: list[NormalizedExam] = field(default_factory=list)
    image_reports: list[ImageReport] = field(default_factory=list)
    lab_panels: list[LabPanel] = field(default_factory=list)
    lab_items: list[LabItem] = field(default_factory=list)
    prescriptions: list[Prescription] = field(default_factory=list)
    drug_items: list[DrugItem] = field(default_factory=list)


# ============================================================================
# Chunks (for Qdrant embedding)
# ============================================================================

@dataclass(frozen=True)
class ClinicalChunk:
    chunk_ref_code: str
    tenant_id: str
    patient_ref_code: str
    examination_ref_code: str | None
    chunk_type: str
    source_ref_type: str
    source_ref_code: str
    parent_ref_code: str | None
    date: str | None
    is_abnormal: bool
    text_for_embedding: str
    content_sha256: str


# ============================================================================
# Query Analysis (SLM structured output)
# ============================================================================

# Intent classes exposed for the structured-output JSON schema.
IntentClassification = Literal["general", "lab_review", "medication", "diagnosis", "timeline"]


class RetrievalPlan(BaseModel):
    sql: bool = False
    vector: bool = False
    graph: bool = False


class QueryAnalysis(BaseModel):
    """Structured analysis produced by the SLM query analyzer.

    Used as the response_format schema with OpenAI-compatible endpoints
    (vLLM guided decoding). All fields are typed so the model must satisfy
    the schema at the transport level — no manual JSON parsing required.
    """

    user_intent: str
    patient_scope: str | None = None
    need_rewrite: bool = False
    rewritten_query: str = ""
    need_hyde: bool = False
    hyde_document: str = ""
    retrieval_plan: RetrievalPlan = Field(default_factory=RetrievalPlan)
    intent_classification: IntentClassification = "general"
    confidence: float = 1.0
    # Optional SLM-generated retrieval inputs. Exposed as schema fields so
    # the model can populate them when retrieval_plan.sql/vector/graph is true.
    sql_query: str = ""
    vector_query: str = ""
    graph_params: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# Retrieval Results
# ============================================================================

@dataclass
class RetrievalCandidate:
    chunk_ref_code: str
    text: str
    score: float
    source: str  # "sql", "vector", "graph"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEvidence:
    source: str  # "patient_graph", "knowledge_graph"
    examination_ref_code: str | None
    text: str
    data: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Memory
# ============================================================================

@dataclass
class MemoryEntry:
    memory_key: str
    memory_value: str
    memory_type: str  # "profile" or "clinical"
    confidence: float = 1.0
    is_active: bool = True


# ============================================================================
# Entity Detection (for knowledge enrichment)
# ============================================================================

@dataclass
class EntityMention:
    entity_type: str  # "drug", "disease", "lab_marker", "symptom"
    raw_name: str
    canonical_name: str
    entity_key: str
    examination_ref_code: str | None
    patient_ref_code: str
    mention_context: str
    mention_type: str  # "diagnosis", "medication", "lab_result", "symptom"
