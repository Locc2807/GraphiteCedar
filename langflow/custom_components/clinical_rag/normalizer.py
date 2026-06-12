from __future__ import annotations

from clinical_rag.normalizer import normalize_bundle

from .base import ThinComponent


class ClinicalNormalizer(ThinComponent):
    display_name = "ClinicalNormalizer"
    category = "Clinical RAG / Ingestion"

    def run(self, parsed_file):
        return normalize_bundle(parsed_file)
