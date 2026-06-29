"""SQL Retriever component - retrieves structured data from PostgreSQL."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data

from config.config import get_settings
from retrieval.sql_retriever import SQLRetriever as _SQLRetriever


class SQLRetrieverComponent(Component):
    display_name = "SQL Retriever"
    description = "Retrieves structured clinical data from PostgreSQL based on query analysis."
    icon = "database"
    name = "SQLRetrieverComponent"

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
        Output(display_name="Candidates", name="candidates", method="retrieve"),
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
            return Data(data={"candidates": [], "source": "sql", "error": "No analysis data"})

        # Always run SQL retrieval for downstream context fusion
        plan = RetrievalPlan(
            sql=True,
            vector=raw.get("retrieval_plan", {}).get("vector", False),
            graph=raw.get("retrieval_plan", {}).get("graph", False),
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
        analysis.sql_query = raw.get("sql_query", "")
        analysis.vector_query = raw.get("vector_query", "")
        analysis.graph_params = raw.get("graph_params", {})

        patient_ref = self.patient_ref_code or raw.get("patient_scope") or None
        settings = get_settings()
        retriever = _SQLRetriever(settings.postgres_dsn)
        candidates = retriever.retrieve(analysis, patient_ref)
        return Data(data={
            "candidates": [c.__dict__ for c in candidates],
            "source": "sql",
            "query_intent": analysis.intent_classification,
            "candidate_count": len(candidates),
        })