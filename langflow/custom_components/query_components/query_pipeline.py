"""Query Pipeline component - runs the full query pipeline end-to-end.

This is an all-in-one component that can be used instead of wiring
individual query components. It calls the QueryPipeline orchestrator
from src/retrieval/query_pipeline.py.
"""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, Message

from config.config import get_settings
from config.clients import Neo4jClient, QdrantClient
from retrieval.query_pipeline import QueryPipeline


class QueryPipelineComponent(Component):
    display_name = "Query Pipeline"
    description = "Runs the full query pipeline: analyze → retrieve → rerank → fuse → generate → validate."
    icon = "workflow"
    name = "QueryPipelineComponent"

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
        HandleInput(
            name="llm",
            display_name="Language Model",
            info="LangChain BaseChatModel for query analysis, generation, safety.",
            input_types=["LanguageModel"],
            required=True,
        ),
        HandleInput(
            name="embeddings",
            display_name="Embeddings Model",
            info="LangChain Embeddings for vector search.",
            input_types=["Embeddings"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Answer", name="answer", method="run"),
    ]

    def run(self) -> Message:
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)

        patient_ref = self.patient_ref_code or None
        settings = get_settings()

        qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        neo4j = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )

        pipeline = QueryPipeline(
            settings.postgres_dsn,
            qdrant,
            self.embeddings,
            self.llm,
            neo4j,
            reranker_base_url=settings.reranker_base_url,
            reranker_api_key=settings.reranker_api_key,
            reranker_model=settings.reranker_model,
        )

        result = pipeline.answer(query_text, patient_ref_code=patient_ref)
        return Message(text=result.get("answer", ""))
