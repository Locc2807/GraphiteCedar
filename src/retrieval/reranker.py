"""NVIDIA cross-encoder reranker with graceful fallback."""
from __future__ import annotations

import logging
from typing import Any

import httpx

from config.models import RetrievalCandidate

logger = logging.getLogger(__name__)


class Reranker:
    """NVIDIA reranking API client (cross-encoder style)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.http = http_client or httpx.Client(timeout=timeout)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_k: int = 5,
    ) -> list[RetrievalCandidate]:
        """Use NVIDIA reranker API to rerank candidates.

        POST to {base_url}/reranking with model, query, and documents.
        Return top_k candidates sorted by reranker score.
        If the reranker fails, fall back to the original order with a warning.
        """
        if not candidates:
            return []
        if len(candidates) <= 1:
            return candidates[:top_k]

        documents = [c.text for c in candidates]
        try:
            rankings = self._call_reranker(query, documents, top_n=top_k)
        except Exception as exc:
            logger.warning("Reranker call failed, falling back to original order: %s", exc)
            return candidates[:top_k]

        if not rankings:
            logger.warning("Reranker returned no rankings; using original order.")
            return candidates[:top_k]

        reranked: list[RetrievalCandidate] = []
        for entry in rankings:
            idx = entry.get("index")
            score = float(
                entry.get("relevance_score")
                or entry.get("logit")
                or 0.0
            )
            if idx is None or idx < 0 or idx >= len(candidates):
                continue
            candidate = candidates[idx]
            # Attach reranker score into metadata without mutating the original dict.
            new_metadata = dict(candidate.metadata)
            new_metadata["reranker_score"] = score
            reranked.append(
                RetrievalCandidate(
                    chunk_ref_code=candidate.chunk_ref_code,
                    text=candidate.text,
                    score=score,
                    source=candidate.source,
                    metadata=new_metadata,
                )
            )
        return reranked[:top_k]

    def _call_reranker(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[dict[str, Any]]:
        url = f"{self.base_url}/reranking"
        body: dict[str, Any] = {
            "model": self.model,
            "query": {"text": query},
            "passages": [{"text": doc} for doc in documents],
            "truncate": "END",
        }
        response = self.http.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"reranker request failed: {response.status_code} {response.text[:500]}"
            )
        data = response.json()
        rankings = data.get("rankings") or data.get("results") or []
        return list(rankings)