"""Graph Retriever component - executes predefined Cypher patterns against Neo4j."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data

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
            input_types=["Data", "JSON"],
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

    def retrieve(self) -> Data:
        from config.models import QueryAnalysis, RetrievalPlan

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
            return Data(data={"evidence": [], "source": "patient_graph", "error": "No analysis data"})

        # Always run graph retrieval for downstream context fusion
        plan = RetrievalPlan(
            sql=raw.get("retrieval_plan", {}).get("sql", False),
            vector=raw.get("retrieval_plan", {}).get("vector", False),
            graph=True,
        )
        analysis = QueryAnalysis(
            user_intent=raw.get("user_intent", ""),
            patient_scope=raw.get("patient_scope"),
            need_rewrite=raw.get("need_rewrite", False),
            rewritten_query=raw.get("rewritten_query", ""),
            need_hyde=raw.get("need_hyde", False),
            hyde_document=raw.get("hyde_document", ""),
            retrieval_plan=plan,
            intent_classification=raw.get("intent_classification", "general"),
            confidence=raw.get("confidence", 1.0),
        )

        patient_ref = self.patient_ref_code or raw.get("patient_scope") or None
        settings = get_settings()
        neo4j = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        retriever = _GraphRetriever(neo4j)
        evidence = retriever.retrieve(analysis, patient_ref)
        return Data(data={
            "evidence": [e.__dict__ for e in evidence],
            "source": "patient_graph",
            "query_intent": analysis.intent_classification,
            "evidence_count": len(evidence),
        })