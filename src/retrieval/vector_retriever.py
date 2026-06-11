"""Vector retriever: Qdrant dense (+ optional sparse) search."""
from __future__ import annotations

import logging
from typing import Any

from config.clients import EmbeddingClient, QdrantClient
from config.models import QueryAnalysis, RetrievalCandidate

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Performs Qdrant hybrid (dense + sparse) search over clinical chunks."""

    def __init__(
        self,
        qdrant: QdrantClient,
        embedder: EmbeddingClient,
        *,
        limit: int = 10,
    ):
        self.qdrant = qdrant
        self.embedder = embedder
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
            query_vector = self.embedder.embed_texts([search_text])[0]
        except Exception as exc:
            logger.warning("Embedding failed for vector retrieval: %s", exc)
            return []

        try:
            results = self.qdrant.search(
                query_vector,
                patient_ref_code=patient_ref_code,
                limit=self.limit,
            )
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
                        "is_abnormal": payload.get("is_abnormal"),
                    },
                )
            )
        return candidates