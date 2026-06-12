from __future__ import annotations

from dataclasses import dataclass, field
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


def build_graph_projection(bundle: NormalizedClinicalBundle) -> GraphProjection:
    graph = GraphProjection()
    graph.nodes.append(_node("Patient", ref_code=bundle.patient_ref_code))
    for exam in bundle.examinations:
        graph.nodes.append(_node("Encounter", ref_code=exam.examination_ref_code, patient_ref_code=exam.patient_ref_code, date=exam.date_of_examination))
        graph.relationships.append(_rel(exam.patient_ref_code, "HAS_ENCOUNTER", exam.examination_ref_code))
    for panel in bundle.lab_panels:
        graph.nodes.append(_node("LabPanel", ref_code=panel.test_ref_code, patient_ref_code=panel.patient_ref_code))
        graph.relationships.append(_rel(panel.examination_ref_code, "HAS_LAB_PANEL", panel.test_ref_code))
    for item in bundle.lab_items:
        graph.nodes.append(_node("LabObservation", ref_code=item.test_item_ref_code, patient_ref_code=item.patient_ref_code, canonical_name=item.action_name or item.action_code, date=item.date_of_examination, abnormal_flag=item.abnormal_flag))
        concept_ref = f"LabTestConcept:{item.action_name or item.action_code}"
        graph.nodes.append(_node("LabTestConcept", ref_code=concept_ref, canonical_name=item.action_name or item.action_code))
        graph.relationships.append(_rel(item.test_ref_code, "HAS_OBSERVATION", item.test_item_ref_code))
        graph.relationships.append(_rel(item.test_item_ref_code, "OF_TEST", concept_ref))
    for report in bundle.image_reports:
        graph.nodes.append(_node("ImagingStudy", ref_code=report.image_analyse_ref_code, patient_ref_code=report.patient_ref_code))
        graph.relationships.append(_rel(report.examination_ref_code, "HAS_IMAGING", report.image_analyse_ref_code))
    for rx in bundle.prescriptions:
        graph.nodes.append(_node("Prescription", ref_code=rx.drug_ref_code, patient_ref_code=rx.patient_ref_code))
        graph.relationships.append(_rel(rx.examination_ref_code, "HAS_PRESCRIPTION", rx.drug_ref_code))
    for item in bundle.drug_items:
        graph.nodes.append(_node("MedicationOrder", ref_code=item.drug_item_ref_code, patient_ref_code=item.patient_ref_code))
        concept_ref = f"DrugConcept:{item.supplies_name or item.supplies_code}"
        graph.nodes.append(_node("DrugConcept", ref_code=concept_ref, canonical_name=item.supplies_name or item.supplies_code))
        graph.relationships.append(_rel(item.drug_ref_code, "CONTAINS", item.drug_item_ref_code))
        graph.relationships.append(_rel(item.drug_item_ref_code, "OF_DRUG", concept_ref))
    return graph
