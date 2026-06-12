from __future__ import annotations

from clinical_rag.chunks import build_chunks

from .base import ThinComponent


class ClinicalChunkBuilder(ThinComponent):
    display_name = "ClinicalChunkBuilder"
    category = "Clinical RAG / Ingestion"

    def run(self, normalized_bundle):
        return build_chunks(normalized_bundle)
