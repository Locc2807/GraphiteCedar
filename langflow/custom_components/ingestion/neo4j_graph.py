from __future__ import annotations

try:
    from clinical_rag.config import get_settings
    from clinical_rag.neo4j_mapper import build_graph_projection
    from clinical_rag.clients import Neo4jClient

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        normalized_bundle = _unwrap(self.normalized_bundle)
        settings = get_settings()
        graph = build_graph_projection(normalized_bundle)
        neo4j_client = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        neo4j_client.upsert_graph(graph)
        self.status = f"Upserted {len(graph.nodes)} nodes, {len(graph.relationships)} rels"
        return {
            "upserted_nodes": len(graph.nodes),
            "upserted_rels": len(graph.relationships),
        }
