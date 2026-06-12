from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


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


@dataclass
class AbnormalResult:
    abnormal_flag: bool | None
    abnormal_direction: str | None
    abnormal_reason: str | None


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
    results_raw: str | None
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
    unit_code: str | None
    unit_name: str | None
    supplies_code: str | None
    supplies_name: str | None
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
    text_for_llm: str
    content_sha256: str


@dataclass(frozen=True)
class RankedClinicalChunk:
    chunk_ref_code: str
    text_for_llm: str
    metadata: dict[str, Any]
    score: float


@dataclass(frozen=True)
class RoutePlan:
    intent: str
    patient_ref_code: str | None
    time_scope: str
    entities: list[str]
    use_neo4j: bool
    use_qdrant: bool
    use_hyde: bool
    chunk_types: list[str]
    prompt_name: str
    date_from: str | None = None
    date_to: str | None = None
    confidence: float = 1.0
    reasoning_summary: str = "deterministic route"


@dataclass(frozen=True)
class FactCandidate:
    patient_ref_code: str
    fact_type: str
    content: str
    normalized_content: str
    confidence: float
    source_type: str
    source_ref_code: str
    sensitivity: str = "normal"
    ttl_days: int | None = None
