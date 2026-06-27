"""Vector Retriever component - performs Qdrant semantic search."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data

from config.config import get_settings
from config.clients import QdrantClient
from retrieval.vector_retriever import VectorRetriever as _VectorRetriever

from retrieval.normalize import normalize_data_payload


class VectorRetrieverComponent(Component):
    display_name = "Vector Retriever"
    description = "Performs Qdrant hybrid search (dense + sparse) for clinical chunks."
    icon = "vector"
    name = "VectorRetrieverComponent"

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
        HandleInput(
            name="embeddings",
            display_name="Embeddings Model",
            input_types=["Embeddings"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Candidates", name="candidates", method="retrieve"),
    ]

    def retrieve(self) -> Data:
        from config.models import QueryAnalysis, RetrievalPlan

        raw = normalize_data_payload(self.analysis)
        if not raw:
            return Data(data={"candidates": [], "source": "vector", "error": "No analysis data"})

        # Always use the vector retrieval path regardless of what the
        # SLM query analyzer suggests — the plan is advisory, not restrictive.
        # Force vector=True so the VectorRetriever backend never short-circuits.
        plan = RetrievalPlan(
            sql=raw.get("retrieval_plan", {}).get("sql", False),
            vector=True,  # Always retrieve vector candidates for downstream fusion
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
        qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        retriever = _VectorRetriever(qdrant, self.embeddings)
        candidates = retriever.retrieve(analysis, patient_ref)
        return Data(data={
            "candidates": [c.__dict__ for c in candidates],
            "source": "vector",
            "query_intent": analysis.intent_classification,
            "candidate_count": len(candidates),
        })