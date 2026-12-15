"""Data models for the Healthcare Graph RAG system."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field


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
    heart_rate: str | None
    temperature: str | None
    breathing_rate: str | None
    weight: str | None
    height: str | None
    bmi: str | None
    raw_payload: dict[str, Any]


@dataclass
class ImageReport:
    image_analyse_ref_code: str
    examination_ref_code: str
    date_of_examination: str | None
    action_code: str | None
    action_name: str | None
    request: str | None
    summary: str | None
    image_links: list[Any] = field(default_factory=list)


@dataclass
class LabPanel:
    test_ref_code: str
    examination_ref_code: str
    test_code: str | None = None
    examination_code: str | None = None
    action_code: str | None = None
    action_name: str | None = None


@dataclass
class LabItem:
    test_item_ref_code: str
    test_ref_code: str
    examination_ref_code: str
    date_of_examination: str | None
    action_code: str | None
    action_name: str | None
    canonical_name: str
    result: str | None
    unit: str | None
    normal_value: str | None


@dataclass
class Prescription:
    drug_ref_code: str
    examination_ref_code: str
    notes: str | None


@dataclass
class DrugItem:
    drug_item_ref_code: str
    drug_ref_code: str
    examination_ref_code: str
    item_order: int | None
    unit_code: str | None
    unit_name: str | None
    supplies_code: str | None
    supplies_name: str | None
    canonical_drug_name: str
    quantity: str | None
    uses: str | None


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
    text: str
    content_sha256: str

    @classmethod
    def from_record(
        cls, record: dict[str, Any], *, default_tenant: str = "default"
    ) -> "ClinicalChunk":
        """Build a chunk from a flat dict (e.g. a Langflow ``Data`` payload).

        Flat records use "" for "not set"; the canonical chunk (and therefore the
        Qdrant payload) uses ``None``, so both ingestion paths store the same thing.
        """

        def optional(key: str) -> str | None:
            value = record.get(key)
            return None if value in (None, "") else str(value)

        return cls(
            chunk_ref_code=str(record.get("chunk_ref_code") or ""),
            tenant_id=str(record.get("tenant_id") or default_tenant),
            patient_ref_code=str(record.get("patient_ref_code") or ""),
            examination_ref_code=optional("examination_ref_code"),
            chunk_type=str(record.get("chunk_type") or ""),
            source_ref_type=str(record.get("source_ref_type") or ""),
            source_ref_code=str(record.get("source_ref_code") or ""),
            parent_ref_code=optional("parent_ref_code"),
            date=optional("date"),
            text=str(record.get("text") or ""),
            content_sha256=str(record.get("content_sha256") or ""),
        )


# ============================================================================
# Query Analysis (SLM structured output)
# ============================================================================

# Intent classes exposed for the structured-output JSON schema.
IntentClassification = Literal["lab_explanation", "medication_guidance", "disease_education", "clinical_timeline", "imaging_interpretation", "general_advice", "general"]


class RetrievalPlan(BaseModel):
    sql: bool = False
    graph: bool = False


class QueryAnalysis(BaseModel):
    """Structured analysis produced by the SLM query analyzer.

    Used as the response_format schema with OpenAI-compatible endpoints
    (vLLM guided decoding). All fields are typed so the model must satisfy
    the schema at the transport level — no manual JSON parsing required.

    Empty-string contract: ``sql_query`` and ``graph_query`` MUST be left
    empty (``""``) when the corresponding ``retrieval_plan`` flag is false.
    ``rewritten_query`` and ``hyde_document`` are always produced; downstream
    consumers treat an empty string as "skip this variant".
    """

    patient_scope: str | None = None
    rewritten_query: str = ""
    hyde_document: str = ""
    retrieval_plan: RetrievalPlan = Field(default_factory=RetrievalPlan)
    intent_classification: IntentClassification = "general"
    confidence: float = 1.0
    # Optional SLM-generated retrieval inputs. Exposed as schema fields so
    # the model can populate them when retrieval_plan.sql/vector/graph is true.
    sql_query: str = ""
    vector_query: str = ""
    graph_query: str = ""
    vector_filter: dict[str, Any] = Field(default_factory=dict)
    graph_params: dict[str, Any] = Field(default_factory=dict)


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
