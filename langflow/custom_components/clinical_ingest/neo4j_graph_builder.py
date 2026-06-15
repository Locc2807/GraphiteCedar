"""Neo4j graph builder: project a NormalizedClinicalBundle into Neo4j.

Thin Langflow wrapper around `ingestion.neo4j_mapper.build_graph_projection`
and `config.clients.Neo4jClient.upsert_patient_graph`. Consumes output from
ClinicalDataParser.
"""
from __future__ import annotations

import logging
from typing import Any

from config.clients import Neo4jClient
from config.config import get_settings
from ingestion.neo4j_mapper import build_graph_projection
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class Neo4jGraphBuilder(Component):
    display_name = "Neo4j Graph Builder"
    description = "Build a Neo4j graph projection from ClinicalDataParser output and upsert it."
    icon = "network"

    inputs = [
        DataInput(
            name="parsed_data",
            display_name="Parsed Data",
            info="Output from ClinicalDataParser.",
        ),
    ]

    outputs = [
        Output(
            display_name="Graph Result",
            name="graph_result",
            method="build_graph",
        ),
    ]

    def build_graph(self) -> Data:
        payload: Any = self.parsed_data
        bundle = None
        if isinstance(payload, Data):
            bundle = payload.data.get("normalized_bundle")
        elif isinstance(payload, dict):
            bundle = payload.get("normalized_bundle")

        if bundle is None:
            logger.warning("Neo4j graph builder received an empty bundle.")
            return Data(data={"nodes": 0, "relationships": 0, "warning": "empty bundle"})

        try:
            graph = build_graph_projection(bundle)
        except Exception as exc:
            logger.exception("build_graph_projection failed")
            return Data(data={"nodes": 0, "relationships": 0, "error": str(exc)})

        settings = get_settings()
        client = Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)

        try:
            client.upsert_patient_graph(graph.nodes, graph.relationships)
        except Exception as exc:
            logger.exception("Neo4j upsert_patient_graph failed")
            return Data(
                data={
                    "nodes": len(graph.nodes),
                    "relationships": len(graph.relationships),
                    "error": str(exc),
                }
            )
        finally:
            client.close()

        return Data(
            data={
                "nodes": len(graph.nodes),
                "relationships": len(graph.relationships),
                "patient_ref_code": bundle.patient_ref_code,
            }
        )