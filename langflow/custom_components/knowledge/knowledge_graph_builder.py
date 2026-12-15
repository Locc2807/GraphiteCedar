"""KnowledgeGraphBuilder component - builds MKG nodes and cross-graph edges.

Receives the normalized bundle from NormalizedBundleOutput, extracts entities
(diseases, drugs, lab markers, symptoms), optionally enriches them via the
KnowledgeFetcher, then MERGEs MKG nodes (:Drug, :Disease, :LabMarker, :Symptom)
and draws cross-graph edges (:IS_DRUG, :HAS_DIAGNOSIS, :IS_MARKER,
:PRESENTS_SYMPTOM) in Neo4j against the existing patient graph.

This component runs as a separate, slower side-step after the patient graph
has been built by Neo4jGraphBuilder.  It is NOT involved in the synchronous
ingestion path.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any

from lfx.custom import Component
from lfx.io import DataInput, HandleInput, Output
from lfx.schema import Data

from config.clients import get_shared_neo4j_client
from config.config import get_settings
from config.models import (
    DrugItem,
    ImageReport,
    LabItem,
    LabPanel,
    NormalizedClinicalBundle,
    NormalizedExam,
    Prescription,
)

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder(Component):
    display_name = "Knowledge Graph Builder"
    description = (
        "Build MKG nodes (:Drug, :Disease, :Symptom, :LabMarker) and "
        "cross-graph edges (:IS_DRUG, :HAS_DIAGNOSIS, :IS_MARKER, "
        ":PRESENTS_SYMPTOM) from a normalized bundle.  Optionally enriches "
        "with ontology IDs via the Knowledge Fetcher."
    )
    icon = "graph"
    name = "KnowledgeGraphBuilder"

    inputs = [
        DataInput(
            name="bundle_data",
            display_name="Bundle Data",
            input_types=["JSON"],
            info="Normalized bundle dict from NormalizedBundle component.",
        ),
        HandleInput(
            name="fetcher",
            display_name="Knowledge Fetcher",
            input_types=["Data"],
            required=False,
            info="Optional KnowledgeFetcherComponent output for ontology enrichment.",
        ),
    ]

    outputs = [
        Output(
            display_name="Graph Builder Result",
            name="graph_builder_result",
            method="build",
        ),
    ]

    @staticmethod
    def _from_dict(data: dict[str, Any]) -> NormalizedClinicalBundle:
        return NormalizedClinicalBundle(
            patient_ref_code=data["patient_ref_code"],
            examinations=[NormalizedExam(**e) for e in data.get("examinations", [])],
            image_reports=[ImageReport(**r) for r in data.get("image_reports", [])],
            lab_panels=[LabPanel(**p) for p in data.get("lab_panels", [])],
            lab_items=[LabItem(**i) for i in data.get("lab_items", [])],
            prescriptions=[Prescription(**p) for p in data.get("prescriptions", [])],
            drug_items=[DrugItem(**d) for d in data.get("drug_items", [])],
        )

    @staticmethod
    def _entity_key(name: str) -> str:
        return hashlib.sha256(name.lower().encode("utf-8")).hexdigest()

    def _extract_entity_facts(
        self, bundle: NormalizedClinicalBundle
    ) -> dict[str, list]:
        facts: dict[str, list] = {
            "disease": [],  # (examination_ref_code, diagnose)
            "drug": [],     # (drug_item_ref_code, canonical_name)
            "lab_marker": [],  # (test_item_ref_code, canonical_name)
            "symptom": [],  # (examination_ref_code, keyword)
        }
        from ingestion.entity_detector import _SYMPTOM_KEYWORDS

        # Diseases
        for exam in bundle.examinations:
            diagnose = (exam.raw_payload.get("diagnose") or "").strip()
            if diagnose:
                facts["disease"].append((exam.examination_ref_code, diagnose))

        # Drugs
        for item in bundle.drug_items:
            name = (item.canonical_drug_name or item.supplies_name or item.supplies_code or "").strip()
            if name:
                facts["drug"].append((item.drug_item_ref_code, name))

        # Lab markers
        for item in bundle.lab_items:
            name = (item.canonical_name or "").strip()
            if name:
                facts["lab_marker"].append((item.test_item_ref_code, name))

        # Symptoms
        for exam in bundle.examinations:
            raw = exam.raw_payload
            text = f"{raw.get('summary') or ''} {raw.get('pathological') or ''}".lower()
            if text.strip():
                for keyword in _SYMPTOM_KEYWORDS:
                    if keyword in text:
                        facts["symptom"].append((exam.examination_ref_code, keyword))

        return facts

    def _enrich(
        self, facts: dict[str, list], fetcher_data: Any
    ) -> dict[str, dict[str, Any]]:
        """Map canonical names → ontology IDs from the fetcher output."""
        enriched: dict[str, dict[str, Any]] = {}  # entity_key → ontology_id
        if fetcher_data:
            rows = (fetcher_data.data or {}).get("results") or []
            for row in rows:
                key = row.get("entity_key", "")
                enriched[key] = row
        return enriched

    def build(self) -> Data:
        # Unwrap bundle_data
        raw = self.bundle_data
        if isinstance(raw, Data):
            bundle_dict: dict[str, Any] | None = raw.data.get("bundle")
        else:
            bundle_dict = None
        if not bundle_dict:
            logger.warning("KnowledgeGraphBuilder received empty bundle_data")
            return Data(data={"linked": 0, "skipped": 0, "error": "empty bundle"})

        bundle = self._from_dict(bundle_dict)
        facts = self._extract_entity_facts(bundle)
        enrichment = self._enrich(facts, getattr(self, "fetcher", None))

        settings = get_settings()
        client = get_shared_neo4j_client(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )

        seen_keys: set[str] = set()
        linked = 0
        skipped = 0

        with client.driver.session() as session:

            def _merge_node(label: str, key_field: str, key_value: str, props: dict) -> None:
                if key_value in seen_keys:
                    return
                seen_keys.add(key_value)
                session.run(
                    f"MERGE (n:{label} {{{key_field}: $key_value}}) SET n += $props",
                    key_value=key_value,
                    props=props,
                )

            # Diseases
            for exam_ref, diagnose in facts["disease"]:
                d_key = self._entity_key(diagnose)
                _merge_node("Disease", "disease_key", d_key, {"name": diagnose})
                session.run(
                    "MATCH (e:Examination {examination_ref_code: $e_ref}) "
                    "MATCH (d:Disease {disease_key: $d_key}) "
                    "MERGE (e)-[:HAS_DIAGNOSIS]->(d)",
                    e_ref=exam_ref, d_key=d_key,
                )
                linked += 1

            # Drugs
            for item_ref, name in facts["drug"]:
                dr_key = self._entity_key(name)
                enr = enrichment.get(dr_key, {})
                props: dict = {"name": name}
                if enr.get("source_id"):
                    props["rxcui"] = enr["source_id"]
                _merge_node("Drug", "drug_key", dr_key, props)
                session.run(
                    "MATCH (m:Medication {drug_item_ref_code: $m_ref}) "
                    "MATCH (d:Drug {drug_key: $d_key}) "
                    "MERGE (m)-[:IS_DRUG]->(d)",
                    m_ref=item_ref, d_key=dr_key,
                )
                linked += 1

            # Lab markers
            for item_ref, name in facts["lab_marker"]:
                lm_key = self._entity_key(name)
                enr = enrichment.get(lm_key, {})
                props = {"name": name}
                if enr.get("source_id"):
                    props["loinc"] = enr["source_id"]
                _merge_node("LabMarker", "lab_marker_key", lm_key, props)
                session.run(
                    "MATCH (lr:LabResult {test_item_ref_code: $lr_ref}) "
                    "MATCH (lm:LabMarker {lab_marker_key: $lm_key}) "
                    "MERGE (lr)-[:IS_MARKER]->(lm)",
                    lr_ref=item_ref, lm_key=lm_key,
                )
                linked += 1

            # Symptoms
            for exam_ref, keyword in facts["symptom"]:
                s_key = self._entity_key(keyword)
                enr = enrichment.get(s_key, {})
                props = {"name": keyword}
                if enr.get("source_id"):
                    props["icd10cm"] = enr["source_id"]
                _merge_node("Symptom", "symptom_key", s_key, props)
                session.run(
                    "MATCH (e:Examination {examination_ref_code: $e_ref}) "
                    "MATCH (s:Symptom {symptom_key: $s_key}) "
                    "MERGE (e)-[:PRESENTS_SYMPTOM]->(s)",
                    e_ref=exam_ref, s_key=s_key,
                )
                linked += 1

        return Data(
            data={
                "linked": linked,
                "skipped": skipped,
                "patient_ref_code": bundle.patient_ref_code,
            }
        )
