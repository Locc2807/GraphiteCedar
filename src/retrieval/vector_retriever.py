"""Vector retriever: Qdrant dense (+ optional sparse) search."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.embeddings import Embeddings

from config.clients import QdrantClient
from config.models import QueryAnalysis, RetrievalCandidate

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Performs Qdrant hybrid (dense + sparse) search over clinical chunks."""

    def __init__(
        self,
        qdrant: QdrantClient,
        embeddings: Embeddings,
        *,
        limit: int = 10,
    ):
        self.qdrant = qdrant
        self.embeddings = embeddings
        self.limit = limit

    def retrieve(
        self,
        analysis: QueryAnalysis,
        patient_ref_code: str | None,
    ) -> list[RetrievalCandidate]:
        """If retrieval_plan.vector is False, return []. Otherwise embed the
        search text and query Qdrant with a patient filter."""
        if not analysis.retrieval_plan.vector:
            return []

        search_text = self._select_search_text(analysis)
        if not search_text:
            logger.warning("Vector retrieval requested but no search text available.")
            return []

        try:
            query_vector = self.embeddings.embed_query(search_text)
        except Exception as exc:
            logger.warning("Embedding failed for vector retrieval: %s", exc)
            return []

        try:
            from qdrant_client import models

            conditions: list = []
            if patient_ref_code:
                conditions.append(
                    models.FieldCondition(
                        key="patient_ref_code",
                        match=models.MatchValue(value=patient_ref_code),
                    )
                )
            qfilter = models.Filter(must=conditions) if conditions else None
            qdrant_result = self.qdrant._client.query_points(
                collection_name=self.qdrant.collection,
                query=query_vector,
                query_filter=qfilter,
                limit=self.limit,
                with_payload=True,
            )
            results = [
                {
                    "chunk_ref_code": p.payload.get("chunk_ref_code"),
                    "text": p.payload.get("text", ""),
                    "score": p.score,
                    "payload": dict(p.payload) if p.payload else {},
                }
                for p in qdrant_result.points
            ]
        except Exception as exc:
            logger.warning("Qdrant search failed: %s", exc)
            return []

        return self._results_to_candidates(results)

    def _select_search_text(self, analysis: QueryAnalysis) -> str:
        """Prefer HyDE document, then rewritten query, then SLM vector_query,
        finally the original user intent."""
        if analysis.need_hyde and analysis.hyde_document:
            return analysis.hyde_document
        if analysis.need_rewrite and analysis.rewritten_query:
            return analysis.rewritten_query
        vector_query = getattr(analysis, "vector_query", "") or ""
        if vector_query:
            return vector_query
        return analysis.user_intent

    def _results_to_candidates(
        self,
        results: list[dict[str, Any]],
    ) -> list[RetrievalCandidate]:
        candidates: list[RetrievalCandidate] = []
        for item in results:
            payload = item.get("payload", {}) or {}
            chunk_ref = item.get("chunk_ref_code") or payload.get("chunk_ref_code") or ""
            text = item.get("text") or payload.get("text_for_embedding", "") or ""
            score = float(item.get("score", 0.0))
            candidates.append(
                RetrievalCandidate(
                    chunk_ref_code=str(chunk_ref),
                    text=text,
                    score=score,
                    source="vector",
                    metadata={
                        "chunk_type": payload.get("chunk_type"),
                        "source_ref_code": payload.get("source_ref_code"),
                        "examination_ref_code": payload.get("examination_ref_code"),
                        "date": payload.get("date"),
                    },
                )
            )
        return candidates