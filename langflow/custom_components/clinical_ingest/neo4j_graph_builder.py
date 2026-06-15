"""Neo4j graph builder: project a NormalizedClinicalBundle into Neo4j.

Thin Langflow wrapper around `ingestion.neo4j_mapper.build_graph_projection`
and `config.clients.Neo4jClient.upsert_patient_graph`.
Accepts raw file data from Read File, parses + normalizes internally.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from config.clients import Neo4jClient
from config.config import get_settings
from ingestion.neo4j_mapper import build_graph_projection
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class Neo4jGraphBuilder(Component):
    display_name = "Neo4j Graph Builder"
    description = (
        "Build a Neo4j graph projection from raw clinical JSON file "
        "and upsert it. Parses + normalizes internally."
    )
    icon = "network"

    inputs = [
        DataInput(
            name="file_data",
            display_name="File Data",
            input_types=["Message", "Data"],
            info="Raw clinical JSON from a built-in Read File component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Graph Result",
            name="graph_result",
            method="build_graph",
        ),
    ]

    def _get_bundle(self) -> Any | None:
        try:
            payload: Any = self.file_data
            if isinstance(payload, Data):
                payload = payload.data.get("text") or payload.data.get("content") or payload.data

            if isinstance(payload, (bytes, bytearray)):
                file_bytes = bytes(payload)
            elif isinstance(payload, str):
                file_bytes = payload.encode("utf-8")
            elif isinstance(payload, dict):
                file_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            else:
                file_bytes = str(payload).encode("utf-8")

            parsed = parse_clinical_json(file_bytes, "clinical_upload.json")
            return normalize_bundle(parsed)
        except Exception:
            logger.exception("Failed to parse + normalize file data")
            return None

    def build_graph(self) -> Data:
        bundle = self._get_bundle()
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
