"""Clinical Reranker component - NVIDIA cross-encoder reranking."""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data

from config.config import get_settings
from retrieval.reranker import Reranker
from retrieval.context_fusion import RetrievalCandidate

from retrieval.normalize import normalize_candidates, normalize_query

logger = logging.getLogger(__name__)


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
            info="Retrieval candidates from one or many retrievers (Data or list of Data).",
            input_types=["Data", "JSON"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Ranked Candidates", name="ranked_candidates", method="rerank"),
    ]

    def rerank(self) -> Data:
        query_text = normalize_query(self.query)
        # WARNING-level logging to capture actual runtime data flow
        logger.warning("RERANKER_INPUT type=%s repr=%s", type(self.candidates), repr(self.candidates)[:1000])
        if isinstance(self.candidates, list):
            logger.warning("RERANKER_INPUT list_length=%d", len(self.candidates))
            for i, item in enumerate(self.candidates):
                logger.warning("RERANKER_INPUT item[%d] type=%s repr=%s", i, type(item), repr(item)[:300])
        raw_candidates = normalize_candidates(self.candidates)
        logger.warning("RERANKER_RAW_CANDIDATES count=%d", len(raw_candidates))
        candidates = [
            RetrievalCandidate(
                chunk_ref_code=item.get("chunk_ref_code", ""),
                text=item.get("text", ""),
                score=float(item.get("score", 0.0)),
                source=item.get("source", ""),
                metadata=item.get("metadata", {}),
            )
            for item in raw_candidates
        ]

        settings = get_settings()
        reranker = Reranker(
            settings.reranker_base_url,
            settings.reranker_api_key,
            settings.reranker_model,
        )
        ranked = reranker.rerank(query_text, candidates, top_k=5)
        logger.warning("RERANKER_RANKED count=%d", len(ranked))
        return Data(data={
            "ranked_candidates": [c.__dict__ for c in ranked],
            "input_count": len(candidates),
            "output_count": len(ranked),
            "query_text": query_text,
        })