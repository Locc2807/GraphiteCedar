"""Graph Retriever component - executes predefined Cypher patterns against Neo4j."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, DataFrame

from config.config import get_settings
from config.clients import Neo4jClient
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
            info="QueryAnalysis from Clinical Query Analyzer.",
            input_types=["Data"],
            required=True,
        ),
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code (optional).",
            required=False,
            value="",
        ),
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

        # Always run graph retrieval for downstream context fusion
        if "retrieval_plan" not in raw or not isinstance(raw["retrieval_plan"], dict):
            raw["retrieval_plan"] = {}
        raw["retrieval_plan"]["graph"] = True

        patient_ref = self.patient_ref_code or raw.get("patient_scope") or None
        settings = get_settings()
        neo4j = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        retriever = _GraphRetriever(neo4j)
        candidates = retriever.retrieve(raw, patient_ref)
        return DataFrame(candidates)