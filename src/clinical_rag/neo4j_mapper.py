from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

from .models import NormalizedClinicalBundle


@dataclass
class GraphProjection:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)


def _node(label: str, **properties) -> dict[str, Any]:
    return {"label": label, "properties": properties}


def _rel(start: str, rel_type: str, end: str) -> dict[str, str]:
    return {"start_ref": start, "type": rel_type, "end_ref": end}


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _normalized_concept(value: str) -> str:
    return _clean_text(value).lower()


def _concept_ref(prefix: str, concept: str) -> str:
    digest = hashlib.sha256(concept.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def _diagnosis_texts(raw_payload: dict[str, Any]) -> list[str]:
    fields = (
        "diagnose",
        "diagnosis",
        "diagnostic",
        "conclusion",
        "summary",
        "clinical_notes",
        "note",
        "reason",
    )
    texts = [_clean_text(raw_payload.get(field)) for field in fields]
    return list(dict.fromkeys(text for text in texts if text))


def _imaging_text(*values: Any) -> str:
    return _clean_text(
        ". ".join(text for text in (_clean_text(value) for value in values) if text)
    )


def build_graph_projection(bundle: NormalizedClinicalBundle) -> GraphProjection:
    graph = GraphProjection()
    graph.nodes.append(_node("Patient", ref_code=bundle.patient_ref_code))
    for exam in bundle.examinations:
        graph.nodes.append(
            _node(
                "Encounter",
                ref_code=exam.examination_ref_code,
                patient_ref_code=exam.patient_ref_code,
                date=exam.date_of_examination,
            )
        )
        graph.relationships.append(
            _rel(exam.patient_ref_code, "HAS_ENCOUNTER", exam.examination_ref_code)
        )
        for index, diagnosis_text in enumerate(
            _diagnosis_texts(exam.raw_payload), start=1
        ):
            mention_ref = f"DiagnosisMention:{exam.examination_ref_code}:{index}"
            condition = _normalized_concept(diagnosis_text)
            condition_ref = _concept_ref("ConditionConcept", condition)
            graph.nodes.append(
                _node(
                    "DiagnosisMention",
                    ref_code=mention_ref,
                    patient_ref_code=exam.patient_ref_code,
                    examination_ref_code=exam.examination_ref_code,
                    text=diagnosis_text,
                )
            )
            graph.nodes.append(
                _node(
                    "ConditionConcept",
                    ref_code=condition_ref,
                    canonical_name=condition,
                    raw_text=diagnosis_text,
                )
            )
            graph.relationships.append(
                _rel(exam.examination_ref_code, "HAS_DIAGNOSIS", mention_ref)
            )
            graph.relationships.append(_rel(mention_ref, "OF_CONDITION", condition_ref))
    dated_exams = sorted(
        (exam for exam in bundle.examinations if exam.date_of_examination),
        key=lambda exam: (
            exam.patient_ref_code,
            exam.date_of_examination,
            exam.examination_ref_code,
        ),
    )
    for first, second in zip(dated_exams, dated_exams[1:], strict=False):
        if first.patient_ref_code == second.patient_ref_code:
            graph.relationships.append(
                _rel(
                    first.examination_ref_code,
                    "NEXT_ENCOUNTER",
                    second.examination_ref_code,
                )
            )
    for panel in bundle.lab_panels:
        graph.nodes.append(
            _node(
                "LabPanel",
                ref_code=panel.test_ref_code,
                patient_ref_code=panel.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(panel.examination_ref_code, "HAS_LAB_PANEL", panel.test_ref_code)
        )
    for item in bundle.lab_items:
        graph.nodes.append(
            _node(
                "LabObservation",
                ref_code=item.test_item_ref_code,
                patient_ref_code=item.patient_ref_code,
                canonical_name=item.action_name or item.action_code,
                date=item.date_of_examination,
                abnormal_flag=item.abnormal_flag,
            )
        )
        concept_ref = f"LabTestConcept:{item.action_name or item.action_code}"
        graph.nodes.append(
            _node(
                "LabTestConcept",
                ref_code=concept_ref,
                canonical_name=item.action_name or item.action_code,
            )
        )
        graph.relationships.append(
            _rel(item.test_ref_code, "HAS_OBSERVATION", item.test_item_ref_code)
        )
        graph.relationships.append(
            _rel(item.test_item_ref_code, "OF_TEST", concept_ref)
        )
    for report in bundle.image_reports:
        graph.nodes.append(
            _node(
                "ImagingStudy",
                ref_code=report.image_analyse_ref_code,
                patient_ref_code=report.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(
                report.examination_ref_code,
                "HAS_IMAGING",
                report.image_analyse_ref_code,
            )
        )
        finding = _normalized_concept(_imaging_text(report.summary, report.request))
        if finding:
            finding_ref = _concept_ref(
                "ImagingFinding", f"{report.image_analyse_ref_code}:{finding}"
            )
            graph.nodes.append(
                _node(
                    "ImagingFinding",
                    ref_code=finding_ref,
                    patient_ref_code=report.patient_ref_code,
                    examination_ref_code=report.examination_ref_code,
                    canonical_name=finding,
                    raw_summary=report.summary,
                    raw_request=report.request,
                )
            )
            graph.relationships.append(
                _rel(report.image_analyse_ref_code, "HAS_FINDING", finding_ref)
            )
        body_structure = _normalized_concept(
            _imaging_text(report.request, report.action_name, report.summary)
        )
        if finding and body_structure:
            body_ref = _concept_ref("BodyStructure", body_structure)
            graph.nodes.append(
                _node("BodyStructure", ref_code=body_ref, canonical_name=body_structure)
            )
            graph.relationships.append(
                _rel(finding_ref, "INVOLVES_BODY_STRUCTURE", body_ref)
            )
    for rx in bundle.prescriptions:
        graph.nodes.append(
            _node(
                "Prescription",
                ref_code=rx.drug_ref_code,
                patient_ref_code=rx.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(rx.examination_ref_code, "HAS_PRESCRIPTION", rx.drug_ref_code)
        )
    for item in bundle.drug_items:
        graph.nodes.append(
            _node(
                "MedicationOrder",
                ref_code=item.drug_item_ref_code,
                patient_ref_code=item.patient_ref_code,
            )
        )
        concept_ref = f"DrugConcept:{item.supplies_name or item.supplies_code}"
        graph.nodes.append(
            _node(
                "DrugConcept",
                ref_code=concept_ref,
                canonical_name=item.supplies_name or item.supplies_code,
            )
        )
        graph.relationships.append(
            _rel(item.drug_ref_code, "CONTAINS", item.drug_item_ref_code)
        )
        graph.relationships.append(
            _rel(item.drug_item_ref_code, "OF_DRUG", concept_ref)
        )
    return graph
