"""Clinical Query Analyzer - SLM that analyzes user query and returns structured output."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message

from config.config import get_settings
from config.clients import LLMClient
from retrieval.query_analyzer import QueryAnalyzer


class ClinicalQueryAnalyzer(Component):
    display_name = "Clinical Query Analyzer"
    description = "Analyzes user query via SLM and returns structured retrieval plan."
    icon = "search"
    name = "ClinicalQueryAnalyzer"

    inputs = [
        HandleInput(
            name="query",
            display_name="User Query",
            info="User's chat message.",
            input_types=["Message"],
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
        Output(display_name="Analysis", name="analysis", method="analyze"),
    ]

    def analyze(self) -> Data:
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)

        patient_ref = self.patient_ref_code or None
        settings = get_settings()
        llm = LLMClient(
            settings.openai_base_url,
            settings.openai_api_key,
            settings.openai_model,
        )
        analyzer = QueryAnalyzer(llm)
        analysis = analyzer.analyze(query_text, patient_ref)
        return Data(data={
            "user_intent": analysis.user_intent,
            "patient_scope": analysis.patient_scope,
            "need_rewrite": analysis.need_rewrite,
            "rewritten_query": analysis.rewritten_query,
            "need_hyde": analysis.need_hyde,
            "hyde_document": analysis.hyde_document,
            "retrieval_plan": {
                "sql": analysis.retrieval_plan.sql,
                "vector": analysis.retrieval_plan.vector,
                "graph": analysis.retrieval_plan.graph,
            },
            "intent_classification": analysis.intent_classification,
            "confidence": analysis.confidence,
            "sql_query": getattr(analysis, "sql_query", ""),
            "vector_query": getattr(analysis, "vector_query", ""),
            "graph_params": getattr(analysis, "graph_params", {}),
        })
