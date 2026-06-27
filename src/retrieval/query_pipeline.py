"""Query pipeline orchestrator.

Wires together the new retrieval components: query analyzer, SQL/vector/graph
retrievers, reranker, context fusion, prompt builder, agent, safety validator,
and memory manager. Exposes a single ``answer()`` method for the FastAPI chat
route.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.clients import (
    Neo4jClient,
    QdrantClient,
)
from .context_fusion import fuse_context
from .graph_tools import GraphRetriever
from .memory_manager import MemoryManager
from .prompt_builder import build_user_context, select_intent_template
from .query_analyzer import QueryAnalyzer
from .reranker import Reranker
from .safety_validator import SafetyValidator
from .sql_retriever import SQLRetriever
from .vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)


class QueryPipeline:
    """End-to-end query pipeline: analyze → retrieve → rerank → fuse → generate → validate."""

    def __init__(
        self,
        postgres_dsn: str,
        qdrant: QdrantClient,
        embeddings: Embeddings,
        model: BaseChatModel,
        neo4j: Neo4jClient,
        *,
        reranker_base_url: str = "",
        reranker_api_key: str = "",
        reranker_model: str = "",
    ):
        self.postgres_dsn = postgres_dsn
        self.qdrant = qdrant
        self.embeddings = embeddings
        self.model = model
        self.neo4j = neo4j

        self.analyzer = QueryAnalyzer(model)
        self.sql_retriever = SQLRetriever(postgres_dsn)
        self.vector_retriever = VectorRetriever(qdrant, embeddings)
        self.graph_retriever = GraphRetriever(neo4j)
        self.reranker = Reranker(reranker_base_url, reranker_api_key, reranker_model)
        self.memory_manager = MemoryManager(postgres_dsn)
        self.safety_validator = SafetyValidator(model)

    def answer(
        self,
        query: str,
        patient_ref_code: str | None = None,
        session_ref_code: str | None = None,
    ) -> dict[str, Any]:
        """Run the full query pipeline and return the answer with evidence."""
        # Generate session ref if not provided
        session_ref_code = (
            session_ref_code
            or f"SESSION:{hashlib.sha256((patient_ref_code or '' + query).encode()).hexdigest()[:12]}"
        )

        # Save user message
        try:
            self.memory_manager.save_chat_message(
                session_ref_code, patient_ref_code, "user", query
            )
        except Exception as exc:
            logger.warning("Failed to save chat message: %s", exc)

        # 1. Analyze query
        analysis = self.analyzer.analyze(query, patient_ref_code)

        # 2. Retrieve from all sources based on plan
        sql_candidates = []
        vector_candidates = []
        graph_evidence = []

        try:
            sql_candidates = self.sql_retriever.retrieve(analysis, patient_ref_code)
        except Exception as exc:
            logger.warning("SQL retrieval failed: %s", exc)

        try:
            vector_candidates = self.vector_retriever.retrieve(analysis, patient_ref_code)
        except Exception as exc:
            logger.warning("Vector retrieval failed: %s", exc)

        try:
            graph_evidence = self.graph_retriever.retrieve(analysis, patient_ref_code)
        except Exception as exc:
            logger.warning("Graph retrieval failed: %s", exc)

        # 3. Rerank combined candidates
        all_candidates = sql_candidates + vector_candidates
        try:
            ranked = self.reranker.rerank(query, all_candidates, top_k=5)
        except Exception as exc:
            logger.warning("Reranking failed, using original order: %s", exc)
            ranked = all_candidates

        # 4. Get memory
        memory_entries = []
        if patient_ref_code:
            try:
                memory_entries = self.memory_manager.get_memory(patient_ref_code)
            except Exception as exc:
                logger.warning("Memory retrieval failed: %s", exc)

        # 5. Fuse context: (SQL, Vector, Graph, Memory)
        fused = fuse_context(sql_candidates, ranked, graph_evidence, memory_entries)

        # 6. Build prompt: select intent template + assemble user context
        system_prompt = select_intent_template(analysis)
        user_prompt = build_user_context(fused, analysis.user_intent, analysis.patient_scope)

        # 7. Generate answer via LLM
        try:
            response = self.model.invoke([SystemMessage(system_prompt), HumanMessage(user_prompt)])
            answer = response.content if isinstance(response.content, str) else str(response.content)
        except Exception as exc:
            logger.warning("LLM answer generation failed: %s", exc)
            answer = (
                "I apologize, but I was unable to generate a response at this time. "
                f"Error: {exc}"
            )

        # 8. Safety validation
        safety_result = {"is_safe": True, "issues": [], "revised_answer": None}
        try:
            safety_result = self.safety_validator.validate(query, answer, fused)
            if not safety_result.get("is_safe", True):
                revised = safety_result.get("revised_answer")
                if revised:
                    answer = revised
        except Exception as exc:
            logger.warning("Safety validation failed: %s", exc)

        # 9. Extract and store memory facts
        new_facts = []
        if patient_ref_code:
            try:
                new_facts = self.memory_manager.extract_and_store(
                    patient_ref_code, query, answer, self.model
                )
            except Exception as exc:
                logger.warning("Memory extraction failed: %s", exc)

        # 10. Save assistant message
        try:
            self.memory_manager.save_chat_message(
                session_ref_code, patient_ref_code, "assistant", answer
            )
        except Exception as exc:
            logger.warning("Failed to save assistant message: %s", exc)

        return {
            "answer": answer,
            "analysis": {
                "user_intent": analysis.user_intent,
                "intent_classification": analysis.intent_classification,
                "retrieval_plan": {
                    "sql": analysis.retrieval_plan.sql,
                    "vector": analysis.retrieval_plan.vector,
                    "graph": analysis.retrieval_plan.graph,
                },
                "confidence": analysis.confidence,
            },
            "evidence": fused.get("all_candidates", []),
            "memory_used": [m.__dict__ for m in memory_entries],
            "new_facts": [f.__dict__ for f in new_facts],
            "safety": safety_result,
            "flow_id": None,
        }
