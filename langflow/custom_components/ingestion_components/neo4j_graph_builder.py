"""Neo4j graph builder: project a NormalizedClinicalBundle into Neo4j.

Thin Langflow wrapper around `ingestion.neo4j_mapper.build_graph_projection`
and `config.clients.Neo4jClient.upsert_patient_graph`.
Receives a pre-normalized bundle dict from NormalizedBundle component.
"""
from __future__ import annotations

import logging
from typing import Any

from config.clients import Neo4jClient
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
from ingestion.neo4j_mapper import build_graph_projection, build_knowledge_projection
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class Neo4jGraphBuilder(Component):
    display_name = "Neo4j Graph Builder"
    description = (
        "Build a Neo4j graph projection from a normalized bundle dict "
        "and upsert it. Receives pre-normalized data from NormalizedBundle component."
    )
    icon = "network"

    inputs = [
        DataInput(
            name="bundle_data",
            display_name="Bundle Data",
            input_types=["JSON"],
            info="Normalized bundle dict from NormalizedBundle component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Graph Result",
            name="graph_result",
            method="build_graph",
        ),
    ]

    @staticmethod
    def _from_dict(data: dict[str, Any]) -> NormalizedClinicalBundle:
        """Reconstruct NormalizedClinicalBundle from an asdict()-produced dict."""

        def _exam(d: dict) -> NormalizedExam:
            return NormalizedExam(**d)

        def _image(d: dict) -> ImageReport:
            return ImageReport(**d)

        def _panel(d: dict) -> LabPanel:
            return LabPanel(**d)

        def _item(d: dict) -> LabItem:
            return LabItem(**d)

        def _rx(d: dict) -> Prescription:
            return Prescription(**d)

        def _drug(d: dict) -> DrugItem:
            return DrugItem(**d)

        return NormalizedClinicalBundle(
            patient_ref_code=data["patient_ref_code"],
            examinations=[_exam(e) for e in data.get("examinations", [])],
            image_reports=[_image(r) for r in data.get("image_reports", [])],
            lab_panels=[_panel(p) for p in data.get("lab_panels", [])],
            lab_items=[_item(i) for i in data.get("lab_items", [])],
            prescriptions=[_rx(p) for p in data.get("prescriptions", [])],
            drug_items=[_drug(d) for d in data.get("drug_items", [])],
        )

    def build_graph(self) -> Data:
        raw = self.bundle_data
        if isinstance(raw, Data):
            bundle_dict: dict[str, Any] | None = raw.data.get("bundle")
        else:
            bundle_dict = None

        if not bundle_dict:
            logger.warning("Neo4j graph builder received an empty bundle.")
            return Data(data={"nodes": 0, "relationships": 0, "warning": "empty bundle"})

        try:
            bundle = self._from_dict(bundle_dict)
        except Exception as exc:
            logger.exception("Failed to reconstruct NormalizedClinicalBundle from dict")
            return Data(data={"nodes": 0, "relationships": 0, "error": str(exc)})

        try:
            patient_graph = build_graph_projection(bundle)
        except Exception as exc:
            logger.exception("build_graph_projection failed")
            return Data(data={"nodes": 0, "relationships": 0, "error": str(exc)})

        try:
            knowledge_graph = build_knowledge_projection(bundle)
        except Exception as exc:
            logger.exception("build_knowledge_projection failed")
            knowledge_graph = None

        settings = get_settings()
        client = Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)

        try:
            client.upsert_patient_graph(patient_graph.nodes, patient_graph.relationships)
            knowledge_edges = 0
            if knowledge_graph is not None and knowledge_graph.nodes:
                knowledge_edges = client.upsert_knowledge_graph(
                    knowledge_graph.nodes, knowledge_graph.relationships
                )
        except Exception as exc:
            logger.exception("Neo4j upsert failed")
            return Data(
                data={
                    "patient_nodes": len(patient_graph.nodes),
                    "patient_relationships": len(patient_graph.relationships),
                    "knowledge_nodes": len(knowledge_graph.nodes) if knowledge_graph else 0,
                    "knowledge_relationships": 0,
                    "error": str(exc),
                }
            )
        finally:
            client.close()

        return Data(
            data={
                "patient_nodes": len(patient_graph.nodes),
                "patient_relationships": len(patient_graph.relationships),
                "knowledge_nodes": len(knowledge_graph.nodes) if knowledge_graph else 0,
                "knowledge_relationships": knowledge_edges if knowledge_graph else 0,
                "patient_ref_code": bundle.patient_ref_code,
            }
        )
