"""Graph Retriever component - executes predefined Cypher patterns against Neo4j."""

from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, DataFrame

from config.config import get_settings
from config.clients import get_shared_neo4j_client
from retrieval.graph_tools import GraphRetriever as _GraphRetriever


class GraphRetrieverComponent(Component):
    display_name = "Graph Retriever"
    description = "Executes predefined Cypher patterns against Neo4j patient graph."
    icon = "graph"
    name = "GraphRetrieverComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis from Query Analyzer.",
            input_types=["Data"],
            required=True,
        )
    ]

    outputs = [
        Output(display_name="Evidence", name="evidence", method="retrieve"),
    ]

    def retrieve(self) -> DataFrame:
        raw = {}
        val = self.analysis
        if val is not None:
            if isinstance(val, list) and val:
                val = val[0]
            if hasattr(val, "data") and isinstance(val.data, dict):
                raw = val.data
            elif isinstance(val, dict):
                raw = val

        if not raw:
            return DataFrame([])

        retrieval_plan = raw.get("retrieval_plan", {})
        if not isinstance(retrieval_plan, dict):
            retrieval_plan = {}
        if not retrieval_plan.get("graph", False):
            return DataFrame([])

        patient_ref = raw.get("patient_scope") or ""
        graph_query = raw.get("graph_query", "")
        graph_params = raw.get("graph_params", {}) or {}
        limit = graph_params.get("limit", 20)

        settings = get_settings()
        neo4j = get_shared_neo4j_client(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        retriever = _GraphRetriever(neo4j)
        candidates = retriever.retrieve(graph_query, patient_ref, limit)
        return DataFrame(candidates)
