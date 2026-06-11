from __future__ import annotations

from clinical_rag.config import get_settings
from clinical_rag.neo4j_mapper import build_graph_projection
from clinical_rag.clients import Neo4jClient

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


class Neo4jClinicalGraphUpserter(Component):
    display_name = "Neo4j Clinical Graph Upserter"
    name = "Neo4jClinicalGraphUpserter"
    description = "Project normalized entities into Neo4j graph with MERGE semantics."
    icon = "network"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="normalized_bundle",
            display_name="Normalized Bundle",
            info="Normalized clinical bundle.",
        ),
    ]
    outputs = [
        Output(
            display_name="Neo4j Upsert Report", name="neo4j_upsert_report", method="run"
        )
    ]

    def run(self, normalized_bundle):
        settings = get_settings()
        graph = build_graph_projection(normalized_bundle)
        neo4j_client = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        neo4j_client.upsert_graph(graph)
        return {
            "upserted_nodes": len(graph.nodes),
            "upserted_rels": len(graph.relationships),
        }
