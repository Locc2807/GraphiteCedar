"""Clinical Reranker component - NVIDIA cross-encoder reranking."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data, Message

from config.config import get_settings
from retrieval.reranker import Reranker
from retrieval.context_fusion import RetrievalCandidate


class ClinicalRerankerComponent(Component):
    display_name = "Clinical Reranker"
    description = "Reranks retrieval candidates using NVIDIA cross-encoder."
    icon = "sort"
    name = "ClinicalRerankerComponent"

    inputs = [
        HandleInput(
            name="query",
            display_name="User Query",
            info="Original user query.",
            input_types=["Message"],
            required=True,
        ),
        HandleInput(
            name="candidates",
            display_name="Candidates",
            info="Retrieval candidates from all retrievers.",
            input_types=["Data", "JSON"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Ranked Candidates", name="ranked_candidates", method="rerank"),
    ]

    def rerank(self) -> Data:
        query = self.query
        if isinstance(query, Message):
            query_text = query.text
        elif hasattr(query, "data"):
            query_text = query.data.get("text", str(query))
        else:
            query_text = str(query)

        raw = self.candidates
        if hasattr(raw, "data"):
            raw = raw.data

        candidates = []
        for item in raw.get("candidates", []):
            candidates.append(RetrievalCandidate(
                chunk_ref_code=item.get("chunk_ref_code", ""),
                text=item.get("text", ""),
                score=float(item.get("score", 0.0)),
                source=item.get("source", ""),
                metadata=item.get("metadata", {}),
            ))

        settings = get_settings()
        reranker = Reranker(
            settings.reranker_base_url,
            settings.reranker_api_key,
            settings.reranker_model,
        )
        ranked = reranker.rerank(query_text, candidates, top_k=5)
        return Data(data={
            "ranked_candidates": [c.__dict__ for c in ranked],
        })
