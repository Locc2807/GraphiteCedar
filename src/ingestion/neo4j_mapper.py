"""Build a Neo4j graph projection from a NormalizedClinicalBundle.

Labels and relationships match schemas/neo4j_schema.cypher exactly:
    Patient, Examination, ImagingReport, LabPanel, LabResult,
    Prescription, Medication
    HAS_EXAMINATION, HAS_IMAGING_REPORT, HAS_LAB_PANEL, HAS_RESULT,
    HAS_PRESCRIPTION, HAS_MEDICATION, NEXT_EXAMINATION
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config.models import NormalizedClinicalBundle


@dataclass
class GraphProjection:
    """Container for nodes and relationships to upsert into Neo4j."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)


def _node(label: str, **properties: Any) -> dict[str, Any]:
    return {"label": label, "properties": properties}


def _rel(start: str, rel_type: str, end: str) -> dict[str, str]:
    return {"start_ref": start, "type": rel_type, "end_ref": end}


def build_graph_projection(
    bundle: NormalizedClinicalBundle,
) -> GraphProjection:
    """Project a normalized clinical bundle into Neo4j nodes + relationships."""
    graph = GraphProjection()

    # Patient
    graph.nodes.append(
        _node(
            "Patient",
            ref_code=bundle.patient_ref_code,
            patient_ref_code=bundle.patient_ref_code,
        )
    )

    # Examinations
    for exam in bundle.examinations:
        graph.nodes.append(
            _node(
                "Examination",
                ref_code=exam.examination_ref_code,
                examination_ref_code=exam.examination_ref_code,
                patient_ref_code=exam.patient_ref_code,
                date=exam.date_of_examination,
            )
        )
        graph.relationships.append(
            _rel(bundle.patient_ref_code, "HAS_EXAMINATION", exam.examination_ref_code)
        )

    # Imaging reports
    for report in bundle.image_reports:
        graph.nodes.append(
            _node(
                "ImagingReport",
                ref_code=report.image_analyse_ref_code,
                image_analyse_ref_code=report.image_analyse_ref_code,
                patient_ref_code=report.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(
                report.examination_ref_code,
                "HAS_IMAGING_REPORT",
                report.image_analyse_ref_code,
            )
        )

    # Lab panels + lab results
    items_by_panel: dict[str, list] = {}
    for item in bundle.lab_items:
        items_by_panel.setdefault(item.test_ref_code, []).append(item)
    for panel in bundle.lab_panels:
        graph.nodes.append(
            _node(
                "LabPanel",
                ref_code=panel.test_ref_code,
                test_ref_code=panel.test_ref_code,
                patient_ref_code=panel.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(panel.examination_ref_code, "HAS_LAB_PANEL", panel.test_ref_code)
        )
        for item in items_by_panel.get(panel.test_ref_code, []):
            graph.nodes.append(
                _node(
                    "LabResult",
                    ref_code=item.test_item_ref_code,
                    test_item_ref_code=item.test_item_ref_code,
                    patient_ref_code=item.patient_ref_code,
                    canonical_name=item.canonical_name,
                    abnormal_flag=item.abnormal_flag,
                    date=item.date_of_examination,
                )
            )
            graph.relationships.append(
                _rel(panel.test_ref_code, "HAS_RESULT", item.test_item_ref_code)
            )

    # Prescriptions + medications
    drug_items_by_rx: dict[str, list] = {}
    for item in bundle.drug_items:
        drug_items_by_rx.setdefault(item.drug_ref_code, []).append(item)
    for rx in bundle.prescriptions:
        graph.nodes.append(
            _node(
                "Prescription",
                ref_code=rx.drug_ref_code,
                drug_ref_code=rx.drug_ref_code,
                patient_ref_code=rx.patient_ref_code,
            )
        )
        graph.relationships.append(
            _rel(rx.examination_ref_code, "HAS_PRESCRIPTION", rx.drug_ref_code)
        )
        for item in drug_items_by_rx.get(rx.drug_ref_code, []):
            graph.nodes.append(
                _node(
                    "Medication",
                    ref_code=item.drug_item_ref_code,
                    drug_item_ref_code=item.drug_item_ref_code,
                    patient_ref_code=item.patient_ref_code,
                    canonical_drug_name=item.canonical_drug_name,
                )
            )
            graph.relationships.append(
                _rel(rx.drug_ref_code, "HAS_MEDICATION", item.drug_item_ref_code)
            )

    # NEXT_EXAMINATION timeline for consecutive exams by date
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
                    "NEXT_EXAMINATION",
                    second.examination_ref_code,
                )
            )

    return graph
