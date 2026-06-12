from __future__ import annotations

from clinical_rag.neo4j_mapper import build_graph_projection

from .base import ThinComponent


class Neo4jClinicalGraphUpserter(ThinComponent):
    display_name = "Neo4jClinicalGraphUpserter"
    name = "Neo4jClinicalGraphUpserter"
    category = "Clinical RAG / Ingestion"

    def run(self, neo4j_client, normalized_bundle):
        graph = build_graph_projection(normalized_bundle)
        neo4j_client.upsert_graph(graph)
        return graph
