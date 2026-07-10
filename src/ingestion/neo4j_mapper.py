"""Build a Neo4j graph projection from a NormalizedClinicalBundle.

Two projections are exposed:

- ``build_graph_projection`` produces the **patient graph** (labels and
  relationships matching the documented patient-graph subset of
  ``schemas/neo4j_schema.cypher``): Patient, Examination, ImagingReport,
  LabPanel, LabResult, Prescription, Medication + HAS_EXAMINATION,
  HAS_IMAGING_REPORT, HAS_LAB_PANEL, HAS_RESULT, HAS_PRESCRIPTION,
  HAS_MEDICATION, NEXT_EXAMINATION.

- ``build_knowledge_projection`` produces the **medical knowledge graph
  (MKG)** alongside the **cross-graph edges** that link the patient graph
  to the MKG: Drug, Disease, Symptom, LabMarker nodes, plus IS_DRUG,
  HAS_DIAGNOSIS, IS_MARKER, PRESENTS_SYMPTOM edges.  MKG nodes are keyed
  by deterministic SHA-256 entity keys derived from the canonical name,
  matching the scheme used by ``entity_detector._entity_key`` so the same
  row in PostgreSQL ``knowledge_registry`` can be looked up by the same
  key.

Both projections return the same ``GraphProjection`` dataclass and are
intended to be persisted in two passes via ``Neo4jClient.upsert_*``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from config.models import NormalizedClinicalBundle

# Symptom keyword list is kept in entity_detector and re-imported here so
# the MKG projection sees exactly the same symptoms the entity detector
# recorded.  Imported lazily to avoid an import cycle.
def _symptom_keywords() -> tuple[str, ...]:
    from ingestion.entity_detector import _SYMPTOM_KEYWORDS

    return _SYMPTOM_KEYWORDS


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
                    canonical_name=item.canonical_name,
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

def _clean(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).strip()

def _entity_key(canonical_name: str) -> str:
    return hashlib.sha256(canonical_name.encode("utf-8")).hexdigest()

def build_knowledge_projection(
    bundle: NormalizedClinicalBundle,
) -> GraphProjection:
    """Project extracted entities into the Medical Knowledge Graph + cross links."""
    graph = GraphProjection()
    seen_mkg_keys: set[str] = set()

    def _ensure_node(label: str, key_field: str, canonical_name: str) -> str:
        key = _entity_key(canonical_name.lower())
        if key not in seen_mkg_keys:
            graph.nodes.append(
                _node(label, **{key_field: key, "name": canonical_name})
            )
            seen_mkg_keys.add(key)
        return key

    # Diseases + HAS_DIAGNOSIS
    for exam in bundle.examinations:
        diagnose = _clean(exam.raw_payload.get("diagnose"))
        if diagnose:
            d_key = _ensure_node("Disease", "disease_key", diagnose)
            graph.relationships.append(
                _rel(exam.examination_ref_code, "HAS_DIAGNOSIS", d_key)
            )

    # Drugs + IS_DRUG
    for item in bundle.drug_items:
        name = _clean(item.canonical_drug_name or item.supplies_name or item.supplies_code)
        if name:
            dr_key = _ensure_node("Drug", "drug_key", name)
            graph.relationships.append(
                _rel(item.drug_item_ref_code, "IS_DRUG", dr_key)
            )

    # LabMarkers + IS_MARKER
    for item in bundle.lab_items:
        name = _clean(item.canonical_name)
        if name:
            lm_key = _ensure_node("LabMarker", "lab_marker_key", name)
            graph.relationships.append(
                _rel(item.test_item_ref_code, "IS_MARKER", lm_key)
            )

    # Symptoms + PRESENTS_SYMPTOM
    keywords = _symptom_keywords()
    for exam in bundle.examinations:
        raw = exam.raw_payload
        text = f"{_clean(raw.get('summary'))} {_clean(raw.get('pathological'))}".lower()
        if not text:
            continue
        for keyword in keywords:
            if keyword in text:
                s_key = _ensure_node("Symptom", "symptom_key", keyword)
                graph.relationships.append(
                    _rel(exam.examination_ref_code, "PRESENTS_SYMPTOM", s_key)
                )

    return graph
