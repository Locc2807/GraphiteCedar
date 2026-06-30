"""Clinical Query Analyzer - SLM that analyzes user query and returns structured output."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message

from config.config import get_settings
from retrieval.query_analyzer import QueryAnalyzer


class ClinicalQueryAnalyzer(Component):
    display_name = "Clinical Query Analyzer"
    description = "Analyzes user query via SLM and returns structured retrieval plan."
    icon = "search"
    name = "ClinicalQueryAnalyzer"

    inputs = [
        HandleInput(
            name="llm",
            display_name="Language Model",
            input_types=["LanguageModel"],
            required=True,
        ),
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
        Output(display_name="Message", name="message", method="build_message"),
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

        if hasattr(self, "llm") and self.llm is not None:
            llm: BaseChatModel = self.llm
        else:
            settings = get_settings()
            llm = ChatOpenAI(
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            )

        analyzer = QueryAnalyzer(llm)
        analysis = analyzer.analyze(query_text, patient_ref)
        return Data(data={
            "message": analysis.message,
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

    def build_message(self) -> Message:
        analysis = self.analyze()
        if analysis.data.get("need_rewrite") and analysis.data.get("rewritten_query"):
            return Message(text=analysis.data["rewritten_query"])
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)
        return Message(text=query_text)
